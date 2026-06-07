"""
figure_mask.py
Utilities for separating figure regions from textual content before VLM
inference.

Threshold changes vs previous version:
    MIN_SCORE         0.50  ->  0.30
    MAX_AREA_RATIO    0.40  ->  0.92

Rationale: on handwritten content, YOLO Figure detections have low
confidence by default (because they're out of distribution). 0.30 keeps
the legitimate ones. The area cap was the bigger bug — anything over
40% was discarded, so the network-diagram pages were never having their
figures extracted. 0.92 only rejects truly absurd "entire page is a
figure" cases (those are almost always YOLO defaulting).

Public API unchanged:
    extract_figures(image, layout_regions, ...)
        -> (masked_image, figure_crops)
"""

from __future__ import annotations
from typing import List, Dict, Tuple, Any
from PIL import Image, ImageDraw

FIGURE_LIKE_TYPES = {"Figure", "Table"}

MIN_SCORE = 0.30

MAX_AREA_RATIO = 0.92

MIN_AREA_RATIO = 0.012  # skip figures smaller than ~1.2% of the page
MIN_SIDE_PX = 40  # skip figures whose shorter side is tiny
MAX_ASPECT_RATIO = 8.0  # skip extreme slivers (long & thin, not 2D)

MASK_PADDING = 4


def extract_figures(
    image: Image.Image,
    layout_regions: List[Dict[str, Any]],
    min_score: float = MIN_SCORE,
    max_area_ratio: float = MAX_AREA_RATIO,
    crop_source: Image.Image = None,
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    """Separate figures from text, with sanity-check filters.

    Args:
        image:        The page to MASK figures out of. This is the image
                      that will be sent to the VLM, so it should be the
                      preprocessed (ghost_clean) page.
        crop_source:  Optional separate image to take figure CROPS from.
                      Pass the deskewed original here so embedded figures
                      keep their natural grayscale instead of the harsh
                      Otsu-binarized look of ghost_clean. Must share
                      `image`'s dimensions. If None, crops come from
                      `image` (backward-compatible behavior).

    Returns:
        masked_image: Copy of `image` with figure regions painted white.
                      This is what gets sent to the VLM.
        figure_crops: [{"bbox":[x1,y1,x2,y2], "crop": PIL.Image,
                        "score": float, "detector_type": str}, ...]
                      sorted by y1 (top-to-bottom).
    """
    crop_from = crop_source if crop_source is not None else image
    page_area = max(1, image.width * image.height)
    figures: List[Dict[str, Any]] = []
    masked = image.copy().convert("RGB")
    draw = ImageDraw.Draw(masked)

    for region in layout_regions:
        if region["type"] not in FIGURE_LIKE_TYPES:
            continue
        if region["score"] < min_score:
            continue

        x1, y1, x2, y2 = region["bbox"]
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        bbox_area = w * h
        area_ratio = bbox_area / page_area
        aspect = max(w, h) / max(1, min(w, h))

        if area_ratio > max_area_ratio:
            print(
                f"[figure_mask] Skipping absurdly-large 'figure' "
                f"(area {area_ratio:.0%} > {max_area_ratio:.0%}); "
                f"score={region['score']:.2f}  bbox={region['bbox']}"
            )
            continue
        if area_ratio < MIN_AREA_RATIO or w < MIN_SIDE_PX or h < MIN_SIDE_PX:
            print(
                f"[figure_mask] Skipping tiny 'figure' "
                f"(area {area_ratio:.1%}, {w}x{h}px); left in page."
            )
            continue
        if aspect > MAX_ASPECT_RATIO:
            print(
                f"[figure_mask] Skipping sliver 'figure' "
                f"(aspect {aspect:.1f}:1, {w}x{h}px); left in page."
            )
            continue

        crop = crop_from.crop((x1, y1, x2, y2)).convert("RGB")

        pad = MASK_PADDING
        draw.rectangle(
            [
                max(0, x1 - pad),
                max(0, y1 - pad),
                min(image.width, x2 + pad),
                min(image.height, y2 + pad),
            ],
            fill=(255, 255, 255),
        )

        figures.append(
            {
                "bbox": [x1, y1, x2, y2],
                "crop": crop,
                "score": region["score"],
                "detector_type": region["type"],
            }
        )

    figures.sort(key=lambda f: f["bbox"][1])
    return masked, figures
