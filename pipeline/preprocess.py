"""
preprocess.py
Optional image preprocessing before layout detection and OCR.
Off by default in v1; enable per-page via the `preprocess_page` function.

Operations:
    - Deskew: corrects small rotation angles via minAreaRect of ink mask.
    - Contrast normalization: CLAHE on grayscale for uneven lighting.

We intentionally avoid binarization here. The layout model and TrOCR both
work better on the original RGB image; binarization is used internally
only inside line segmentation.
"""

from __future__ import annotations
import numpy as np
import cv2
from PIL import Image


def preprocess_page(image: Image.Image,
                    do_deskew: bool = False,
                    do_clahe: bool = False) -> Image.Image:
    """Apply optional cleanups to a page image."""
    arr = np.array(image.convert('RGB'))

    if do_clahe:
        arr = _apply_clahe(arr)

    if do_deskew:
        arr = _deskew(arr)

    return Image.fromarray(arr)


def _apply_clahe(rgb: np.ndarray) -> np.ndarray:
    """CLAHE on the L-channel in LAB color space."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def _deskew(rgb: np.ndarray, max_angle_deg: float = 10.0) -> np.ndarray:
    """Estimate skew via the minimum-area rect of the ink mask and rotate.

    Only corrects small angles (|angle| <= max_angle_deg) to avoid
    catastrophic rotations from noisy estimates.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31, C=15
    )
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 100:
        return rgb

    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV returns angle in [-90, 0); normalize to a small correction
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) > max_angle_deg:
        return rgb  # refuse extreme corrections; likely a bad estimate

    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        rgb, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
