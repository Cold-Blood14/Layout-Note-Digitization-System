"""
post.py
Region post-processing utilities applied after a detector returns.

    apply_nms                Remove near-duplicate detections (IoU-based).
    drop_contained           Drop regions fully contained inside others.
    merge_text_columns       Merge vertically adjacent text-type regions
                              that are in the same column.
    sort_reading_order       Top-to-bottom, then left-to-right.
"""

from __future__ import annotations
from typing import List, Dict, Any


TEXT_LIKE = {"Text", "PlainText", "Title", "List"}


def _bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / max(1, union)


def _bbox_contains(outer, inner, slack: float = 0.95) -> bool:
    """Does `outer` contain at least `slack` fraction of `inner`'s area?"""
    ox1, oy1, ox2, oy2 = outer
    ix1, iy1, ix2, iy2 = inner
    cx1, cy1 = max(ox1, ix1), max(oy1, iy1)
    cx2, cy2 = min(ox2, ix2), min(oy2, iy2)
    cw, ch = max(0, cx2 - cx1), max(0, cy2 - cy1)
    inter = cw * ch
    area_i = max(1, (ix2 - ix1) * (iy2 - iy1))
    return (inter / area_i) >= slack


def apply_nms(regions: List[Dict[str, Any]],
              iou_threshold: float = 0.55) -> List[Dict[str, Any]]:
    """Standard NMS keyed by detection score."""
    if not regions:
        return []
    sorted_regions = sorted(regions, key=lambda r: r["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    while sorted_regions:
        current = sorted_regions.pop(0)
        kept.append(current)
        sorted_regions = [
            r for r in sorted_regions
            if _bbox_iou(current["bbox"], r["bbox"]) < iou_threshold
        ]
    return kept


def drop_contained(regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop regions whose bbox is essentially contained inside another's.

    Keeps the LARGER one. Useful when YOLO emits both a tight detection
    around a formula and a looser one wrapping the same area.
    """
    if not regions:
        return []
    by_area = sorted(
        regions,
        key=lambda r: (r["bbox"][2] - r["bbox"][0]) *
                      (r["bbox"][3] - r["bbox"][1]),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []
    for r in by_area:
        if any(_bbox_contains(k["bbox"], r["bbox"]) for k in kept):
            continue
        kept.append(r)
    return kept


def _horizontal_overlap(a, b) -> float:
    ax1, _, ax2, _ = a
    bx1, _, bx2, _ = b
    ox1, ox2 = max(ax1, bx1), min(ax2, bx2)
    overlap = max(0, ox2 - ox1)
    minw = min(ax2 - ax1, bx2 - bx1)
    return overlap / max(1, minw)


def merge_text_columns(regions: List[Dict[str, Any]],
                       max_vertical_gap: int = 28,
                       min_horizontal_overlap: float = 0.5,
                       ) -> List[Dict[str, Any]]:
    """Merge vertically adjacent same-column text regions into single blocks.

    Non-text regions are passed through unchanged.
    """
    text_regions = [r for r in regions if r["type"] in TEXT_LIKE]
    other_regions = [r for r in regions if r["type"] not in TEXT_LIKE]
    text_regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))

    merged: List[Dict[str, Any]] = []
    for r in text_regions:
        if not merged:
            merged.append(dict(r))
            continue
        last = merged[-1]
        gap = r["bbox"][1] - last["bbox"][3]
        h_over = _horizontal_overlap(last["bbox"], r["bbox"])
        if 0 <= gap <= max_vertical_gap and h_over >= min_horizontal_overlap:
            last["bbox"] = [
                min(last["bbox"][0], r["bbox"][0]),
                last["bbox"][1],
                max(last["bbox"][2], r["bbox"][2]),
                r["bbox"][3],
            ]
            # Score: keep the max
            last["score"] = max(last["score"], r["score"])
        else:
            merged.append(dict(r))

    return merged + other_regions


def sort_reading_order(regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Top-to-bottom, then left-to-right within bands."""
    return sorted(regions, key=lambda r: (r["bbox"][1], r["bbox"][0]))
