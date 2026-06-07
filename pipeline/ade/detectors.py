"""
detectors.py
Layout detection strategies. All return a list of region dicts:
    {"type": str, "bbox": [x1,y1,x2,y2], "score": float}

Three strategies:
    YOLODetector    — DocLayout-YOLO (deep model). Best when it works,
                       hallucinates Figure on handwritten content.
    xycut_detect    — Classical recursive XY-cut. Deterministic, works
                       on any image with reasonable text-vs-whitespace
                       contrast. No classification (everything is "Text").
    whole_page      — Final fallback. One region covering the whole image.
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np
import cv2
from PIL import Image

from pipeline.ade.profiler import DocumentProfile


# ─────────────────────────── DocLayout-YOLO ─────────────────────────────

DOCLAYOUT_LABELS = {
    0: "Title", 1: "PlainText", 2: "Abandon", 3: "Figure",
    4: "FigureCaption", 5: "Table", 6: "TableCaption",
    7: "TableFootnote", 8: "IsolateFormula", 9: "FormulaCaption",
}

HF_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
HF_FILE = "doclayout_yolo_docstructbench_imgsz1024.pt"
DEFAULT_CONF = 0.05
DEFAULT_IMGSZ = 1024


class YOLODetector:
    """Lazy-loaded DocLayout-YOLO wrapper."""

    def __init__(self, conf: float = DEFAULT_CONF, imgsz: int = DEFAULT_IMGSZ):
        self.conf = conf
        self.imgsz = imgsz
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from doclayout_yolo import YOLOv10
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "Missing dependency: pip install doclayout-yolo huggingface_hub"
            ) from e
        print(f"[ade.yolo] Loading {HF_REPO}/{HF_FILE} ...")
        weights = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
        self._model = YOLOv10(weights)
        print(f"[ade.yolo] Ready.")

    def detect(self, image: Image.Image) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        arr = np.array(image.convert('RGB'))
        results = self._model.predict(
            arr, imgsz=self.imgsz, conf=self.conf, verbose=False
        )
        regions: List[Dict[str, Any]] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                x1, y1, x2, y2 = [int(v) for v in box.tolist()]
                cls_id = int(cls.item())
                regions.append({
                    "type": DOCLAYOUT_LABELS.get(cls_id, f"Unknown_{cls_id}"),
                    "bbox": [x1, y1, x2, y2],
                    "score": round(float(conf.item()), 4),
                })
        regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        return regions


# ─────────────────────────── XY-cut (classical) ─────────────────────────

def xycut_detect(image: Image.Image,
                 profile: DocumentProfile,
                 paragraph_gap_multiplier: float = 1.6,
                 min_paragraph_gap_px: int = 18,
                 classify: bool = True,
                 ) -> List[Dict[str, Any]]:
    """Layout segmentation via line detection + paragraph grouping,
    followed by classical type classification per region.

    Algorithm:
        1. Detect individual text LINES via line_segment.
        2. Group lines into paragraphs by gap > 1.6 * median_line_height.
        3. Tighten each paragraph's horizontal bounds via projection.
        4. (optional) Classify each region as Text / Figure / Mixed
           based on visual statistics. Without this, every region is
           "Text" and figure_mask never extracts diagrams.
    """
    from pipeline.line_segment import segment_lines

    region_np = np.array(image.convert('RGB'))
    h, w = region_np.shape[:2]
    gray = cv2.cvtColor(region_np, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=31, C=15
    )

    # Step 1: detect individual lines with a LIGHT dilation that bridges
    # within-line ascender/descender gaps but preserves inter-line gaps.
    line_bands = segment_lines(
        region_np,
        min_ink_ratio=0.04,
        min_line_height=8,
        dilation_height=10,
        padding=2,
    )

    if not line_bands:
        return []

    # Step 2: determine the paragraph-gap threshold from the data itself.
    heights = [y1 - y0 for y0, y1 in line_bands]
    median_height = float(np.median(heights))
    paragraph_gap = max(min_paragraph_gap_px,
                        int(median_height * paragraph_gap_multiplier))

    # Step 3: walk lines, start a new paragraph when gap > threshold.
    paragraphs: List[List[Tuple[int, int]]] = [[line_bands[0]]]
    for i in range(1, len(line_bands)):
        prev_end = line_bands[i - 1][1]
        curr_start = line_bands[i][0]
        gap = curr_start - prev_end
        if gap > paragraph_gap:
            paragraphs.append([line_bands[i]])
        else:
            paragraphs[-1].append(line_bands[i])

    # Step 4: each paragraph becomes one region; tighten its horizontal bounds.
    regions: List[Dict[str, Any]] = []
    pad = 8
    for para in paragraphs:
        y_top = para[0][0]
        y_bot = para[-1][1]
        slab = binary[max(0, y_top): min(h, y_bot)]
        if slab.size == 0:
            continue
        v_proj = (slab > 0).sum(axis=0)
        col_min_ink = max(3, int((y_bot - y_top) * 0.04))
        cols_with_ink = np.where(v_proj > col_min_ink)[0]
        if cols_with_ink.size == 0:
            continue
        x_left = int(cols_with_ink.min())
        x_right = int(cols_with_ink.max() + 1)

        regions.append({
            "type": "PlainText",  # default; classifier may revise to Figure/Mixed
            "bbox": [
                max(0, x_left - pad),
                max(0, y_top - pad),
                min(w, x_right + pad),
                min(h, y_bot + pad),
            ],
            "score": 1.0,
        })

    # Step 5: classify each region using classical features (line
    # periodicity, component height variance, horizontal fill).
    # This is where Figure / Mixed labels come from on the XY-cut path.
    if classify and regions:
        from pipeline.ade.classify import classify_regions
        regions = classify_regions(image, regions, replace_type=True)

    return regions


# ─────────────────────────── Whole-page fallback ────────────────────────

def whole_page_region(image_size: Tuple[int, int]) -> List[Dict[str, Any]]:
    """One region covering the whole image. Final-fallback strategy."""
    w, h = image_size
    return [{
        "type": "FullPage",
        "bbox": [0, 0, w, h],
        "score": 1.0,
    }]
