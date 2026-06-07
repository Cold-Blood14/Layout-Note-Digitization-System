"""
line_segment.py
Splits a multi-line text region into individual single-line crops.

Algorithm (no model):
    1. Adaptive threshold the region (handles uneven lighting).
    2. Compute raw horizontal projection — NO dilation. Dilation merges
       closely-spaced lines on dense handwriting.
    3. 1D Gaussian smoothing of the projection to bridge within-line
       variations (loops, gaps between characters of the same line).
    4. Adaptive threshold from document's own statistics:
           cutoff = threshold_scale * P(threshold_percentile, nonzero_rows)
    5. Above-cutoff contiguous runs >= min_line_height are line bands.

Parameters are exposed so callers can override per use-case.

Backwards-compat note: the old `dilation_height` parameter is accepted
but ignored; the new algorithm doesn't dilate.
"""

from __future__ import annotations
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image


def segment_lines(
    region_np: np.ndarray,
    min_ink_ratio: float = 0.05,  # kept for API compat
    min_line_height: int = 8,
    dilation_height: int = 20,  # kept for API compat
    padding: int = 8,
    adaptive_block_size: int = 31,
    adaptive_C: int = 15,
    smoothing_window: int = 7,
    threshold_percentile: float = 30.0,
    threshold_scale: float = 0.40,
) -> List[Tuple[int, int]]:
    """Return [(y_top, y_bottom), ...] line ranges within the region.

    Args:
        region_np:             HxWx3 RGB or HxW grayscale array.
        min_line_height:       Drop bands shorter than this.
        padding:               Pixels added above/below each band.
        adaptive_block_size,
        adaptive_C:            Adaptive threshold parameters.
        smoothing_window:      1D smoothing kernel length for projection.
        threshold_percentile,
        threshold_scale:       Document-adaptive cutoff for line vs gap.

    Returns:
        List of (y_top, y_bottom) tuples (padded), in vertical order.
    """
    if region_np.ndim == 2:
        gray = region_np
    else:
        gray = cv2.cvtColor(region_np, cv2.COLOR_RGB2GRAY)
    h, _ = gray.shape

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=adaptive_block_size,
        C=adaptive_C,
    )

    # Raw projection — no vertical dilation, that merges close lines
    h_proj = (binary > 0).sum(axis=1).astype(np.float32)

    # Smooth 1D to bridge intra-line variation
    if smoothing_window > 1:
        if smoothing_window % 2 == 0:
            smoothing_window += 1
        sigma = smoothing_window / 3.0
        h_proj_smooth = cv2.GaussianBlur(
            h_proj.reshape(-1, 1),
            (1, smoothing_window),
            sigma,
        ).flatten()
    else:
        h_proj_smooth = h_proj

    # Adaptive cutoff from nonzero ink statistics
    nonzero = h_proj_smooth[h_proj_smooth > 0]
    if nonzero.size == 0:
        return []
    cutoff = max(
        2.0, float(np.percentile(nonzero, threshold_percentile)) * threshold_scale
    )

    # Above-cutoff contiguous runs
    is_text = h_proj_smooth > cutoff
    lines: List[Tuple[int, int]] = []
    in_band, start = False, 0
    for i in range(h):
        if not in_band and is_text[i]:
            in_band, start = True, i
        elif in_band and not is_text[i]:
            if i - start >= min_line_height:
                y0 = max(0, start - padding)
                y1 = min(h, i + padding)
                lines.append((y0, y1))
            in_band = False
    if in_band and (h - start) >= min_line_height:
        y0 = max(0, start - padding)
        lines.append((y0, h))

    return lines


def extract_line_crops(region_pil: Image.Image, **segment_kwargs) -> List[Image.Image]:
    """Convenience wrapper: returns list of cropped PIL line images."""
    region_np = np.array(region_pil.convert("RGB"))
    line_ranges = segment_lines(region_np, **segment_kwargs)
    return [region_pil.crop((0, y0, region_pil.width, y1)) for (y0, y1) in line_ranges]
