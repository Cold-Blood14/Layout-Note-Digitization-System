"""
profiler.py
Cheap document-image characteristics used by the agent for strategy
selection and by the validator for thresholds.

Notable replacement from earlier versions:

    Line detection now uses adaptive thresholding of a smoothed
    projection profile, NOT dilation + fixed threshold. The previous
    algorithm undercounted lines on dense handwritten pages because
    vertical dilation merged closely-spaced lines into one "block" and
    the fixed ink threshold (proportional to width) didn't adapt to
    the document's actual ink statistics.

    The new algorithm:
        1. Compute raw horizontal projection (no dilation).
        2. Apply 1D Gaussian smoothing to bridge within-line variations
           (small whitespace gaps between letters of one line).
        3. Compute threshold = 0.4 * P30(nonzero rows). This is the
           document's own ink statistic; it scales with the page.
        4. Above-threshold contiguous runs >= min_line_height are lines.

We also now return `line_height_cv` — coefficient of variation of
detected line heights. Text content has uniform line heights (cv < 0.5).
Diagrams with mixed elements (small dots, tall arrows, boxed labels) have
high cv (> 0.7). This is the page-level signal that disambiguates
"13 actual paragraph lines" (text page) from "13 rows-of-diagram-elements
counted as lines" (figure page).
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple
import numpy as np
import cv2
from PIL import Image


@dataclass
class DocumentProfile:
    """Cheaply-computed image characteristics for strategy selection."""

    width: int
    height: int
    aspect_ratio: float

    # Content density
    ink_pixels: int
    ink_density: float
    estimated_lines: int
    line_height_cv: float  # coefficient of variation of line heights;
    # high cv => mixed/figure content, low cv => text

    # Layout hints
    estimated_columns: int
    skew_angle_deg: float

    # Quality cues
    contrast: float
    has_uniform_bg: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"DocumentProfile({self.width}x{self.height}, "
            f"aspect={self.aspect_ratio:.2f}, "
            f"ink_density={self.ink_density:.2%}, "
            f"~{self.estimated_lines} lines (cv={self.line_height_cv:.2f}), "
            f"{self.estimated_columns} col, "
            f"skew={self.skew_angle_deg:.1f}°, "
            f"contrast={self.contrast:.1f}, "
            f"uniform_bg={self.has_uniform_bg})"
        )


# ─────────────────────── shared line detection ──────────────────────────


def find_line_bands(
    binary: np.ndarray,
    min_line_height: int = 8,
    smoothing_window: int = 7,
    threshold_percentile: float = 30.0,
    threshold_scale: float = 0.40,
) -> List[Tuple[int, int]]:
    """Detect horizontal text-line bands via smoothed adaptive projection.

    Args:
        binary:               Foreground-positive binary image (HxW uint8).
        min_line_height:      Drop bands shorter than this.
        smoothing_window:     1D Gaussian kernel length for projection
                               smoothing. Must be odd. Bridges within-line
                               variations (e.g., loops in handwriting).
        threshold_percentile: Use this percentile of nonzero rows to
                               compute the line/gap threshold.
        threshold_scale:      Multiply the percentile by this. Lower =
                               more sensitive (more lines).

    Returns:
        List of (y_top, y_bot) tuples in vertical order.
    """
    if binary.ndim != 2:
        raise ValueError("binary must be 2D")
    h, _ = binary.shape

    # Raw horizontal projection. No dilation — dilation merges close lines.
    h_proj = (binary > 0).sum(axis=1).astype(np.float32)

    # 1D Gaussian smoothing along the y-axis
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

    # Adaptive threshold from document's own statistics
    nonzero = h_proj_smooth[h_proj_smooth > 0]
    if nonzero.size == 0:
        return []
    threshold = max(
        2.0, float(np.percentile(nonzero, threshold_percentile)) * threshold_scale
    )

    # Above-threshold contiguous regions
    is_text = h_proj_smooth > threshold
    bands: List[Tuple[int, int]] = []
    in_band = False
    start = 0
    for i in range(h):
        if not in_band and is_text[i]:
            in_band, start = True, i
        elif in_band and not is_text[i]:
            if i - start >= min_line_height:
                bands.append((start, i))
            in_band = False
    if in_band and (h - start) >= min_line_height:
        bands.append((start, h))

    return bands


# ─────────────────────── profile computation ────────────────────────────


def profile_document(image: Image.Image) -> DocumentProfile:
    """Compute a quick profile of the document image."""
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Adaptive binarization handles uneven lighting (camera shadows etc.)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=15,
    )

    ink_pixels = int((binary > 0).sum())
    ink_density = ink_pixels / max(1, h * w)

    # Line bands (adaptive algorithm)
    bands = find_line_bands(binary)
    line_count = len(bands)

    # Coefficient of variation of line heights — page-level shape signal.
    # Low cv => uniform text; high cv => mixed/figure content.
    if bands:
        heights = np.array([y2 - y1 for y1, y2 in bands], dtype=np.float32)
        line_height_cv = float(heights.std() / max(1.0, float(heights.mean())))
    else:
        line_height_cv = 0.0

    # Column estimate via central-strip ink check
    v_proj_full = (binary > 0).sum(axis=0)
    mid = w // 2
    central_strip = v_proj_full[mid - w // 8 : mid + w // 8]
    side_avg = (v_proj_full[: w // 4].mean() + v_proj_full[-w // 4 :].mean()) / 2
    estimated_columns = (
        2 if (central_strip.mean() < 0.15 * side_avg and side_avg > 0) else 1
    )

    # Skew estimate (informational only; deskew uses projection-based method)
    edges = cv2.Canny(gray, 60, 180)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, threshold=int(w * 0.3))
    skew_angle = 0.0
    if lines is not None and len(lines) > 0:
        angles = []
        for r_t in lines[:50]:
            theta = r_t[0][1]
            deg = (theta * 180 / np.pi) - 90
            if abs(deg) < 30:
                angles.append(deg)
        if angles:
            skew_angle = float(np.median(angles))

    # Background uniformity heuristic
    contrast = float(gray.std())
    bg_pixels = gray[binary == 0]
    has_uniform_bg = (bg_pixels.std() < 30) if bg_pixels.size > 0 else False

    return DocumentProfile(
        width=w,
        height=h,
        aspect_ratio=w / max(1, h),
        ink_pixels=ink_pixels,
        ink_density=ink_density,
        estimated_lines=line_count,
        line_height_cv=line_height_cv,
        estimated_columns=estimated_columns,
        skew_angle_deg=skew_angle,
        contrast=contrast,
        has_uniform_bg=bool(has_uniform_bg),
    )
