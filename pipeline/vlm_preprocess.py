"""
vlm_preprocess.py
Image cleanup for downstream tasks. Two distinct goals are served by
different modes:

    For OCR / VLM input: preserve stroke gradient and anti-aliasing so
    the recognizer sees the natural shape of each character. Modes
    'photocopy' and 'light' do this.

    For layout detection: maximize stroke vs background separation,
    even at the cost of stroke softness. Mode 'ghost_clean' does this
    via a mask-based approach (find the strokes via adaptive
    thresholding, force every other pixel to pure white).

Modes:

    'none'         Identity. Baseline for comparison.
    'light'        Single CLAHE pass. Minimal change.
    'photocopy'    CLAHE + background normalization + mild gamma.
                   Removes uneven lighting without binarizing.
    'ghost_clean'  Mask-based reconstruction. Adaptive threshold finds
                   real strokes; everything else is forced to white.
                   ELIMINATES ghost text from reverse notebook pages.

The previous 'aggressive' mode was renamed to 'ghost_clean' and the
implementation was completely replaced — the old version amplified
ghost text via CLAHE rather than removing it.

Coordinates are preserved across all modes (intensity-only operations).
Optional deskew is a separate step exposed as `deskew(image)`.
"""

from __future__ import annotations
from typing import Tuple
import cv2
import numpy as np
from PIL import Image

MODES = ("none", "light", "photocopy", "ghost_clean")

# Backwards-compat alias (in case any caller imported the old name)
MODES_LEGACY = {"default": "photocopy", "aggressive": "ghost_clean"}


def vlm_preprocess(image: Image.Image, mode: str = "photocopy") -> Image.Image:
    """Apply preprocessing of the requested mode. Returns a new PIL image."""
    mode = MODES_LEGACY.get(mode, mode)
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose one of: {MODES}")

    if mode == "none":
        return image.convert("RGB")

    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if mode == "light":
        return _apply_light(gray)
    if mode == "photocopy":
        return _apply_photocopy(gray)
    if mode == "ghost_clean":
        return _apply_ghost_clean(gray)

    raise AssertionError(f"unreachable: mode {mode!r}")


# ──────────────────────────── implementations ───────────────────────────


def _apply_light(gray: np.ndarray) -> Image.Image:
    """Single CLAHE pass for already-clean inputs."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_GRAY2RGB))


def _apply_photocopy(gray: np.ndarray) -> Image.Image:
    """CLAHE + background normalization + mild gamma + light contrast.

    Designed for OCR/VLM input: removes uneven lighting and shadows
    without destroying stroke softness. Does NOT remove ghost text on
    its own.
    """
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g = clahe.apply(gray)

    # Background normalization: divide by wide Gaussian-blurred copy
    bg = cv2.GaussianBlur(g, (0, 0), sigmaX=35, sigmaY=35)
    bg = np.clip(bg, 30, 255).astype(np.float32)
    flat = (g.astype(np.float32) / bg) * 220.0
    flat = np.clip(flat, 0, 255).astype(np.uint8)

    # Mild gamma to deepen real strokes without bringing up faints
    inv_gamma = 1.0 / 0.92
    table = ((np.arange(256) / 255.0) ** inv_gamma * 255).astype(np.uint8)
    out = cv2.LUT(flat, table)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_GRAY2RGB))


def _apply_ghost_clean(gray: np.ndarray) -> Image.Image:
    """Mask-based ghost-text removal via Otsu thresholding.

    Steps:
        1. Background-normalize to flatten uneven lighting.
        2. Otsu's threshold finds the optimal stroke/background separator
           from the GLOBAL intensity histogram. This is bimodal-aware:
           the histogram has one peak from background+ghost (light) and
           another from real strokes (dark). Otsu places the threshold
           in the valley between them.
        3. Tighten the threshold slightly (subtract a margin) so ghost
           pixels that sit at the edge of the dark cluster are forced
           out.
        4. Apply mask: stroke pixels keep their normalized intensity;
           everything else becomes pure white.
        5. Light CLAHE on the surviving strokes.

    Why this beats adaptive thresholding:
        Adaptive uses a LOCAL neighborhood. In dense areas, ghost text
        clusters can dominate their own local average and "vote
        themselves in" as foreground. Otsu uses the WHOLE-IMAGE
        histogram so the threshold reflects true paper-vs-stroke
        contrast regardless of local density variations.

        Also: removed the (2,2) dilation that was growing real strokes
        outward into nearby ghost pixels.
    """
    # 1. Background normalization
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=45, sigmaY=45)
    bg = np.clip(bg, 30, 255).astype(np.float32)
    norm = (gray.astype(np.float32) / bg) * 220.0
    norm = np.clip(norm, 0, 255).astype(np.uint8)

    # 2. Otsu threshold (global, bimodal-aware)
    otsu_val, mask = cv2.threshold(
        norm,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # 3. Tighten the threshold by a small margin so borderline-ghost
    # pixels don't sneak in. Without this, the darker tail of the bg+ghost
    # cluster can fall just on the wrong side of Otsu's split.
    margin = 8
    tight_thresh = max(0, int(otsu_val) - margin)
    mask = (norm < tight_thresh).astype(np.uint8) * 255

    # 4. Reconstruct: keep original intensity at stroke pixels, white elsewhere.
    # No dilation — dilation pulls neighboring ghost pixels into the mask.
    out = np.full_like(norm, 255)
    out[mask > 0] = norm[mask > 0]

    # 5. Light CLAHE on surviving strokes for OCR-friendliness
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    out = clahe.apply(out)

    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_GRAY2RGB))


# ─────────────────────────── deskew ────────────────────────────────────


def estimate_skew_angle(
    image: Image.Image,
    angle_range: float = 3.0,
    coarse_step: float = 0.5,
    fine_step: float = 0.1,
    downsample_to: int = 800,
) -> float:
    """Projection-based skew estimation.

    Algorithm:
        1. Binarize the image via adaptive thresholding.
        2. Downsample to keep rotation/projection cheap.
        3. Coarse pass: try rotations from -angle_range to +angle_range
           at coarse_step degrees. At each angle, compute horizontal
           ink-projection variance. High variance = sharp peaks = text
           lines are horizontal at this angle.
        4. Fine pass: refine ±coarse_step around the best coarse angle
           at fine_step degrees.
        5. Return the best angle in degrees.

    Why projection-based and not Hough:
        Hough lines pick up letter slant, diagonal strokes, and arrow
        edges in addition to genuine baselines. Their median is biased
        by these on handwritten content. Projection variance is a
        direct measure of "are text lines aligned with rows" — slanted
        characters within a horizontal line don't shift the line's
        ink concentration vertically, so they don't fool the score.

    Positive return value => page is rotated clockwise; rotate by
    -angle to straighten.
    """
    gray = np.array(image.convert("L"))
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=15,
    )

    # Downsample for speed; skew detection doesn't need full resolution.
    h, w = binary.shape
    if max(h, w) > downsample_to:
        scale = downsample_to / max(h, w)
        binary = cv2.resize(
            binary,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    h, w = binary.shape
    center = (w / 2.0, h / 2.0)

    def score_at(angle: float) -> float:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            binary,
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
        proj = (rotated > 0).sum(axis=1).astype(np.float32)
        # Variance of projection profile: high when text lines are
        # crisp horizontal bands; low when ink is smeared across rows.
        return float(proj.std())

    # Coarse search
    coarse_angles = np.arange(-angle_range, angle_range + coarse_step, coarse_step)
    coarse_scores = [score_at(float(a)) for a in coarse_angles]
    best_coarse_idx = int(np.argmax(coarse_scores))
    best_coarse = float(coarse_angles[best_coarse_idx])

    # Fine search around the best coarse angle
    fine_angles = np.arange(
        best_coarse - coarse_step,
        best_coarse + coarse_step + fine_step,
        fine_step,
    )
    fine_scores = [score_at(float(a)) for a in fine_angles]
    best_fine_idx = int(np.argmax(fine_scores))
    return float(fine_angles[best_fine_idx])


def deskew(
    image: Image.Image,
    min_angle_to_apply: float = 0.5,
    max_abs_angle: float = 3.0,
) -> Tuple[Image.Image, float]:
    """Auto-rotate the image to straighten it.

    Args:
        image:               PIL image (any mode).
        min_angle_to_apply:  Skip rotation if |angle| is below this (deg).
        max_abs_angle:       Maximum rotation considered; the estimator
                             searches within ±max_abs_angle.

    Returns:
        (rotated_image, angle_applied_in_degrees).
        angle_applied is 0.0 if no rotation was needed.
    """
    angle = estimate_skew_angle(image, angle_range=max_abs_angle)

    if abs(angle) < min_angle_to_apply:
        return image, 0.0

    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        rgb,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(rotated), angle
