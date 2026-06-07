""" """

from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import cv2
from PIL import Image

from pipeline.ade.classify import classify_region
from pipeline.ade.profiler import find_line_bands, DocumentProfile

# Region types treated as running text (used only by the optional coverage net).
TEXT_LIKE = {"Text", "PlainText", "Title", "List"}
MERGEABLE = TEXT_LIKE | {"Mixed"}
FIGURE_LIKE = {"Figure", "Table"}

# Noise thresholds. A real text line or figure is never this small at full
# capture resolution; anything below is a sliver or stray mark.
MIN_SIDE_PX = 24
MIN_AREA_RATIO = 0.0015
MAX_FIGURE_ASPECT = 8.0


def _is_noise(
    bbox: List[int], page_area: int, min_side: int, min_area_ratio: float
) -> bool:
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    if w < min_side or h < min_side:
        return True
    if (w * h) / max(1, page_area) < min_area_ratio:
        return True
    return False


def _is_sliver_figure(bbox: List[int], max_aspect: float) -> bool:
    """True if a Figure-typed bbox is too thin to be a real diagram."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    aspect = max(w, h) / max(1, min(w, h))
    return aspect > max_aspect


# ─────────────────────── optional coverage net ─────────────────────────


def _line_pitch(profile: DocumentProfile) -> float:
    if profile.estimated_lines and profile.estimated_lines > 0:
        return profile.height / float(profile.estimated_lines)
    return profile.height / 25.0


def _page_binary(image: Image.Image) -> np.ndarray:
    """Foreground-positive binary of the page (matches profiler settings)."""
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=15,
    )


def _coverage_regions(
    image: Image.Image, kept: List[Dict[str, Any]], profile: DocumentProfile, gap: float
) -> List[Dict[str, Any]]:
    """Find inked text lines not covered by any kept region; emit blocks."""
    binary = _page_binary(image)
    bands = find_line_bands(binary)
    if not bands:
        return []

    covered_spans = [(r["bbox"][1], r["bbox"][3]) for r in kept]

    def is_covered(y1: int, y2: int) -> bool:
        cy = (y1 + y2) / 2.0
        return any(s <= cy <= e for s, e in covered_spans)

    uncovered = [(y1, y2) for (y1, y2) in bands if not is_covered(y1, y2)]
    if not uncovered:
        return []

    text_boxes = [r["bbox"] for r in kept if r["type"] in MERGEABLE]
    if text_boxes:
        col_x1 = min(b[0] for b in text_boxes)
        col_x2 = max(b[2] for b in text_boxes)
    else:
        col_x1 = int(profile.width * 0.04)
        col_x2 = int(profile.width * 0.96)

    groups: List[List[tuple]] = [[uncovered[0]]]
    for y1, y2 in uncovered[1:]:
        if y1 - groups[-1][-1][1] <= gap:
            groups[-1].append((y1, y2))
        else:
            groups.append([(y1, y2)])

    extra: List[Dict[str, Any]] = []
    for g in groups:
        bbox = [col_x1, g[0][0], col_x2, g[-1][1]]
        result = classify_region(image, tuple(bbox))
        extra.append(
            {
                "bbox": bbox,
                "type": "PlainText" if result["type"] == "Figure" else result["type"],
                "score": 0.40,
                "detector_type": "coverage",
                "_merged_count": 1,
            }
        )
    return extra


# ─────────────────────────── public API ────────────────────────────────


def consolidate_regions(
    image: Image.Image,
    regions: List[Dict[str, Any]],
    profile: DocumentProfile,
    min_side_px: int = MIN_SIDE_PX,
    min_area_ratio: float = MIN_AREA_RATIO,
    max_fig_aspect: float = MAX_FIGURE_ASPECT,
    ensure_coverage: bool = False,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """De-noise raw detector regions into clean OCR units. Does NOT merge.

    Steps:
        1. Drop noise (slivers, stray marks) regardless of type.
        2. Drop sliver "figures" (long, narrow Figure-typed boxes).
        3. (optional, off by default) add coverage blocks for inked lines
           that no region covers, so nothing is silently dropped.

    Surviving regions are returned unchanged, in reading order. Whitespace
    owns structure; this pass only removes junk.

    Args:
        image:    The image detection ran on (deskewed / ghost_clean).
        regions:  Raw region dicts from the chosen strategy.
        profile:  DocumentProfile for the page (line pitch, dimensions).
        ensure_coverage: enable the coverage safety net (adds regions).

    Returns:
        De-noised regions sorted in reading order.
    """
    if not regions:
        return regions

    page_area = profile.width * profile.height

    # 1 + 2. Drop noise (any type) and sliver "figures" (high aspect).
    kept: List[Dict[str, Any]] = []
    for r in regions:
        if _is_noise(r["bbox"], page_area, min_side_px, min_area_ratio):
            continue
        if r["type"] in FIGURE_LIKE and _is_sliver_figure(r["bbox"], max_fig_aspect):
            continue
        kept.append(r)
    n_dropped = len(regions) - len(kept)

    # 3. Optional coverage safety net (adds, never merges).
    if ensure_coverage:
        gap = _line_pitch(profile)
        extra = _coverage_regions(image, kept, profile, gap)
        if extra and debug:
            print(
                f"[consolidate] +{len(extra)} coverage block(s) "
                f"for uncovered text lines"
            )
        kept = kept + extra

    kept.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))

    if debug:
        print(
            f"[consolidate] {len(regions)} raw -> {len(kept)} units "
            f"(dropped {n_dropped} noise; merge=OFF, "
            f"coverage={'on' if ensure_coverage else 'off'})"
        )
        for i, r in enumerate(kept):
            print(f"  unit {i:02d}: type={r['type']:<10} bbox={r['bbox']}")

    return kept
