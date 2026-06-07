"""
whitespace.py
Recursive XY-cut layout detection using whitespace gutter analysis.

Algorithm:
    At each step, given a rectangular region:
        1. Compute horizontal projection (rows of ink) and vertical
           projection (columns of ink) within the region.
        2. Find the LARGEST horizontal whitespace gutter — a contiguous
           run of rows below threshold.
        3. Find the LARGEST vertical whitespace gutter.
        4. If both exist, pick the wider one. Cut along it.
        5. Recurse on the two resulting sub-rectangles.
        6. Stop when no gutter exceeds the minimum size, or recursion
           depth reaches max_depth.

What this beats vs the previous linear (horizontal-only) "XY-cut":
    The previous algorithm only cut horizontally. On documents with any
    vertical structure (columns, side notes, multi-pane diagrams), it
    produced one giant region covering the full width even when there
    was clear vertical whitespace separating distinct content.

    Recursive whitespace XY-cut handles BOTH directions, with the cut
    direction chosen per-region based on which has the more prominent
    gutter. This is the classical document-analysis algorithm from the
    pre-deep-learning era — well-understood, deterministic, no training
    data bias.

The output regions are classified Text / Figure / Mixed using the same
classical classifier in pipeline.ade.classify.
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2
from PIL import Image

from pipeline.ade.profiler import DocumentProfile


def whitespace_detect(image: Image.Image,
                      profile: Optional[DocumentProfile] = None,
                      max_depth: int = 5,
                      min_region_w: int = 80,
                      min_region_h: int = 60,
                      min_h_gutter: int = 20,
                      min_v_gutter: int = 40,
                      ink_row_threshold_ratio: float = 0.025,
                      ink_col_threshold_ratio: float = 0.025,
                      classify: bool = True,
                      ) -> List[Dict[str, Any]]:
    """Recursive whitespace-based XY-cut.

    Args:
        image:                  Input PIL image.
        profile:                Unused; accepted for API compatibility with
                                xycut_detect.
        max_depth:              Hard recursion cap.
        min_region_w/h:         Don't subdivide regions smaller than this.
        min_h_gutter:           A horizontal gutter must be at least this
                                many pixels tall to be a valid cut.
        min_v_gutter:           A vertical gutter must be at least this
                                many pixels wide. Larger than horizontal
                                because column separators are rarer in notes.
        ink_row_threshold_ratio:Fraction of region width below which a row
                                is considered whitespace.
        ink_col_threshold_ratio:Same for columns vs region height.
        classify:               Apply text/figure/mixed classification to
                                output regions.
    """
    arr = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=31, C=15,
    )

    h, w = binary.shape
    leaf_bboxes = _rxy_recurse(
        binary,
        bbox=(0, 0, w, h),
        depth=0,
        max_depth=max_depth,
        min_region_w=min_region_w,
        min_region_h=min_region_h,
        min_h_gutter=min_h_gutter,
        min_v_gutter=min_v_gutter,
        ink_row_threshold_ratio=ink_row_threshold_ratio,
        ink_col_threshold_ratio=ink_col_threshold_ratio,
    )

    # Tighten each leaf to its actual ink extent (drop empty padding)
    regions: List[Dict[str, Any]] = []
    pad = 6
    for bbox in leaf_bboxes:
        tight = _tighten_to_ink(binary, bbox, pad=pad)
        if tight is None:
            continue
        regions.append({
            "type":  "PlainText",     # default, classifier may revise
            "bbox":  list(tight),
            "score": 1.0,
        })

    # Sort reading order
    regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))

    if classify and regions:
        from pipeline.ade.classify import classify_regions
        regions = classify_regions(image, regions, replace_type=True)

    return regions


# ─────────────────────── core recursive cut ─────────────────────────────

def _rxy_recurse(binary: np.ndarray,
                 bbox: Tuple[int, int, int, int],
                 depth: int,
                 max_depth: int,
                 min_region_w: int,
                 min_region_h: int,
                 min_h_gutter: int,
                 min_v_gutter: int,
                 ink_row_threshold_ratio: float,
                 ink_col_threshold_ratio: float,
                 ) -> List[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1

    # Stop conditions
    if depth >= max_depth or w < 2 * min_region_w or h < 2 * min_region_h:
        return [bbox]

    sub = binary[y1:y2, x1:x2]

    # Horizontal gutter search
    h_proj = (sub > 0).sum(axis=1)
    h_thresh = max(2, w * ink_row_threshold_ratio)
    h_gutter = _largest_low_run(h_proj, threshold=h_thresh,
                                min_run_length=min_h_gutter)

    # Vertical gutter search
    v_proj = (sub > 0).sum(axis=0)
    v_thresh = max(2, h * ink_col_threshold_ratio)
    v_gutter = _largest_low_run(v_proj, threshold=v_thresh,
                                min_run_length=min_v_gutter)

    h_gutter_size = (h_gutter[1] - h_gutter[0]) if h_gutter else 0
    v_gutter_size = (v_gutter[1] - v_gutter[0]) if v_gutter else 0

    if h_gutter_size == 0 and v_gutter_size == 0:
        return [bbox]

    # Pick the more prominent gutter (larger in pixels). Ties go to
    # horizontal because most academic notes are single-column with
    # paragraph-style horizontal structure.
    if h_gutter_size >= v_gutter_size:
        cut_top = y1 + h_gutter[0]
        cut_bot = y1 + h_gutter[1]
        top_bbox = (x1, y1, x2, cut_top)
        bot_bbox = (x1, cut_bot, x2, y2)
        return (
            _rxy_recurse(binary, top_bbox, depth + 1, max_depth,
                         min_region_w, min_region_h,
                         min_h_gutter, min_v_gutter,
                         ink_row_threshold_ratio, ink_col_threshold_ratio)
            +
            _rxy_recurse(binary, bot_bbox, depth + 1, max_depth,
                         min_region_w, min_region_h,
                         min_h_gutter, min_v_gutter,
                         ink_row_threshold_ratio, ink_col_threshold_ratio)
        )
    else:
        cut_left = x1 + v_gutter[0]
        cut_right = x1 + v_gutter[1]
        left_bbox = (x1, y1, cut_left, y2)
        right_bbox = (cut_right, y1, x2, y2)
        return (
            _rxy_recurse(binary, left_bbox, depth + 1, max_depth,
                         min_region_w, min_region_h,
                         min_h_gutter, min_v_gutter,
                         ink_row_threshold_ratio, ink_col_threshold_ratio)
            +
            _rxy_recurse(binary, right_bbox, depth + 1, max_depth,
                         min_region_w, min_region_h,
                         min_h_gutter, min_v_gutter,
                         ink_row_threshold_ratio, ink_col_threshold_ratio)
        )


# ─────────────────────── helpers ────────────────────────────────────────

def _largest_low_run(values: np.ndarray,
                     threshold: float,
                     min_run_length: int,
                     ) -> Optional[Tuple[int, int]]:
    """Return (start, end) of the longest run of values <= threshold,
    or None if no qualifying run exists. Excludes runs touching the edges
    (those are margins, not gutters)."""
    n = len(values)
    if n == 0:
        return None

    best: Optional[Tuple[int, int]] = None
    best_size = 0
    in_run = False
    start = 0

    for i in range(n):
        if values[i] <= threshold:
            if not in_run:
                in_run, start = True, i
        else:
            if in_run:
                # Closed a run. Reject runs touching the start edge.
                if start > 0 and i < n:
                    size = i - start
                    if size >= min_run_length and size > best_size:
                        best_size = size
                        best = (start, i)
                in_run = False

    # Don't include runs touching the end edge

    return best


def _tighten_to_ink(binary: np.ndarray,
                    bbox: Tuple[int, int, int, int],
                    pad: int = 6,
                    ) -> Optional[Tuple[int, int, int, int]]:
    """Shrink a region's bbox to its actual ink extent. Returns None if
    the region is essentially empty."""
    x1, y1, x2, y2 = bbox
    sub = binary[y1:y2, x1:x2]
    if sub.size == 0:
        return None
    h_proj = (sub > 0).sum(axis=1)
    v_proj = (sub > 0).sum(axis=0)

    h_idx = np.where(h_proj > 0)[0]
    v_idx = np.where(v_proj > 0)[0]
    if h_idx.size == 0 or v_idx.size == 0:
        return None

    new_y1 = max(y1, y1 + int(h_idx.min()) - pad)
    new_y2 = min(y2, y1 + int(h_idx.max()) + pad + 1)
    new_x1 = max(x1, x1 + int(v_idx.min()) - pad)
    new_x2 = min(x2, x1 + int(v_idx.max()) + pad + 1)

    if new_y2 - new_y1 < 10 or new_x2 - new_x1 < 10:
        return None

    return (new_x1, new_y1, new_x2, new_y2)
