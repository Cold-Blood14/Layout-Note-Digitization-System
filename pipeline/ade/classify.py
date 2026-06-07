"""
classify.py
Classical text/figure region classifier.

Given a region crop from a document image, classifies it as one of:
    Text     — multiple consistent-height text lines
    Figure   — diagram, chart, or no detectable text lines
    Mixed    — looks like both (e.g., labeled diagram)

The classifier is deterministic, fast, and explainable. It is NOT a
trained model. Features used:

    line_count       Number of horizontal text-line bands detected via
                     projection profile. Text-like regions have many.
                     Figures have few or none.

    line_height_cv   Coefficient of variation of detected line heights.
                     Text has uniform line height (cv < 0.4). Figures
                     produce a mix of short label-height bands and tall
                     stroke-height bands (cv > 0.6).

    horizontal_fill  Average fraction of width occupied by ink per
                     detected line. Text fills consistently. Figures
                     fill sporadically (lots of whitespace within boxes).

    cc_height_cv     Coefficient of variation of connected-component
                     heights. Text components are uniform in height
                     (characters of similar size). Figure components
                     vary wildly (small dots, long arrows, boxes).

Decision rules (in order):
    line_count == 0                  => Figure
    line_count <= 2 and tall region  => Figure (likely a diagram)
    line_height_cv > 0.7             => Mixed (heading + diagram)
    cc_height_cv  > 1.0              => Mixed
    otherwise                         => Text

The thresholds are tuned conservatively. We err toward Text because
mis-typing a Figure as Text loses less downstream than mis-typing Text
as Figure (which would route real notes through figure-extraction).
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple
import numpy as np
import cv2
from PIL import Image


# Output region types
TEXT = "PlainText"      # use this label so it routes like YOLO's Text
FIGURE = "Figure"
MIXED = "Mixed"


@dataclass
class ClassifyFeatures:
    line_count: int
    line_height_mean: float
    line_height_cv: float
    horizontal_fill_mean: float
    cc_count: int
    cc_height_cv: float
    aspect_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ─────────────────────── feature extraction ─────────────────────────────

def _find_line_bands(binary: np.ndarray,
                     dilation_h: int = 6,
                     min_ink_ratio: float = 0.03,
                     min_line_height: int = 6,
                     ) -> List[Tuple[int, int]]:
    """Find horizontal line bands via projection. Returns [(y_top, y_bot), ...]"""
    h, w = binary.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dilation_h))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    h_proj = (dilated > 0).sum(axis=1)
    min_ink = max(2, int(w * min_ink_ratio))

    bands: List[Tuple[int, int]] = []
    in_block = False
    start = 0
    for y, val in enumerate(h_proj):
        if not in_block and val > min_ink:
            in_block, start = True, y
        elif in_block and val <= min_ink:
            if y - start >= min_line_height:
                bands.append((start, y))
            in_block = False
    if in_block and (h - start) >= min_line_height:
        bands.append((start, h))
    return bands


def _extract_features(crop: np.ndarray) -> ClassifyFeatures:
    """Compute classification features for a grayscale crop."""
    h, w = crop.shape
    aspect_ratio = w / max(1, h)

    binary = cv2.adaptiveThreshold(
        crop, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21, C=10,
    )

    # Line detection
    bands = _find_line_bands(binary)
    line_count = len(bands)

    if bands:
        line_heights = np.array([y2 - y1 for y1, y2 in bands], dtype=np.float32)
        line_height_mean = float(line_heights.mean())
        line_height_cv = float(
            line_heights.std() / max(1.0, line_heights.mean())
        )
    else:
        line_height_mean = 0.0
        line_height_cv = 0.0

    # Per-line horizontal fill (fraction of width that is ink)
    fills = []
    for y1, y2 in bands:
        if y2 > y1:
            slab = binary[y1:y2]
            v_proj = (slab > 0).sum(axis=0)
            fills.append(float((v_proj > 0).mean()))
    horizontal_fill_mean = float(np.mean(fills)) if fills else 0.0

    # Connected-component statistics (skip background label 0)
    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_comp > 1:
        heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
        # Filter noise: drop components < 3 px tall
        heights = heights[heights >= 3]
        if heights.size > 0:
            cc_height_cv = float(heights.std() / max(1.0, heights.mean()))
            cc_count = int(heights.size)
        else:
            cc_height_cv = 0.0
            cc_count = 0
    else:
        cc_height_cv = 0.0
        cc_count = 0

    return ClassifyFeatures(
        line_count=line_count,
        line_height_mean=line_height_mean,
        line_height_cv=line_height_cv,
        horizontal_fill_mean=horizontal_fill_mean,
        cc_count=cc_count,
        cc_height_cv=cc_height_cv,
        aspect_ratio=aspect_ratio,
    )


# ─────────────────────── decision rules ─────────────────────────────────

def _decide(features: ClassifyFeatures,
            crop_height: int, crop_width: int,
            ) -> Tuple[str, float, List[str]]:
    """Apply decision rules. Returns (type, confidence, reasons)."""
    reasons: List[str] = []

    # Very small regions: default to text — too little signal to do
    # anything else.
    if crop_height < 30 or crop_width < 30:
        return TEXT, 0.5, ["tiny region defaults to Text"]

    # Rule 1: no detectable text lines
    if features.line_count == 0:
        return FIGURE, 0.80, ["no horizontal line bands detected"]

    # Rule 2: very few lines on a tall region (likely a diagram with
    # a stray label)
    if features.line_count <= 2 and (crop_height / max(1, crop_width)) > 0.8:
        reasons.append(f"only {features.line_count} lines on tall region")
        return FIGURE, 0.70, reasons

    # Rule 3: line heights vary wildly (mixed content)
    if features.line_count >= 3 and features.line_height_cv > 0.7:
        reasons.append(f"line heights vary (cv={features.line_height_cv:.2f})")
        return MIXED, 0.65, reasons

    # Rule 4: connected components vary wildly in height
    if features.cc_count >= 20 and features.cc_height_cv > 1.0:
        reasons.append(f"components vary (cv={features.cc_height_cv:.2f})")
        return MIXED, 0.60, reasons

    # Rule 5: very low horizontal fill (sparse content in detected lines)
    # Suggests a diagram with labels rather than paragraph text
    if features.line_count >= 1 and features.horizontal_fill_mean < 0.15:
        reasons.append(
            f"low horizontal fill ({features.horizontal_fill_mean:.2f})"
        )
        return FIGURE, 0.55, reasons

    # Default: Text
    confidence = min(0.95, 0.50 + 0.05 * features.line_count)
    reasons.append(
        f"{features.line_count} consistent lines "
        f"(cv={features.line_height_cv:.2f})"
    )
    return TEXT, confidence, reasons


# ─────────────────────── public API ─────────────────────────────────────

def classify_region(image: Image.Image,
                    bbox: Tuple[int, int, int, int],
                    return_features: bool = False,
                    ) -> Dict[str, Any]:
    """Classify a region. Returns dict with 'type', 'confidence', 'reasons'.

    If return_features=True, also includes the raw feature dict.
    """
    x1, y1, x2, y2 = bbox
    crop = np.array(image.crop((x1, y1, x2, y2)).convert('L'))
    h, w = crop.shape

    if h < 5 or w < 5:
        return {
            "type": TEXT,
            "confidence": 0.5,
            "reasons": ["region too small to classify"],
        }

    features = _extract_features(crop)
    rtype, conf, reasons = _decide(features, h, w)

    result = {"type": rtype, "confidence": conf, "reasons": reasons}
    if return_features:
        result["features"] = features.to_dict()
    return result


def classify_regions(image: Image.Image,
                     regions: List[Dict[str, Any]],
                     replace_type: bool = True,
                     ) -> List[Dict[str, Any]]:
    """Apply classify_region to every region. Mutates and returns the list.

    If replace_type=True, overwrites the region's 'type' field. Always
    annotates 'classify_confidence' and 'classify_reasons'.
    """
    for r in regions:
        result = classify_region(image, tuple(r["bbox"]))
        r["classify_type"] = result["type"]
        r["classify_confidence"] = result["confidence"]
        r["classify_reasons"] = result["reasons"]
        if replace_type:
            r["type"] = result["type"]
    return regions
