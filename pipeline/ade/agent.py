"""
agent.py
ADE orchestrator. Chooses among detection strategies and returns a
validated layout.

New in this version:
    - Optional preprocessing applied to the image BEFORE detection.
      The high-contrast filter that helps the VLM also helps YOLO on
      photographed handwritten content. Detection runs on the cleaned
      image, but bounding boxes are valid on the original (same
      dimensions; preprocessing is intensity-only).
    - Page-type classification (text-dominant / figure-dominant / mixed)
      via the profile is now an explicit ADEResult field so callers
      (run.py, figure_mask) can branch on it.

Decision logic:

    1. Profile the document (lines, ink density, columns, etc.)
    2. Preprocess (CLAHE + bg flatten) if enabled.
    3. Try YOLO on the cleaned image, post-process, validate.
       Validator now uses page_type from the profile:
           text-dominant pages reject large Figure detections.
           figure-dominant pages accept them.
    4. If YOLO fails, try XY-cut on the cleaned image.
    5. Otherwise fall back to whole-page.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import time

from PIL import Image

from pipeline.ade.profiler import DocumentProfile, profile_document
from pipeline.ade.detectors import YOLODetector, xycut_detect, whole_page_region
from pipeline.ade.post import (
    apply_nms,
    drop_contained,
    merge_text_columns,
    sort_reading_order,
)
from pipeline.ade.validator import validate, ValidationResult
from pipeline.ade.consolidate import consolidate_regions


def _page_type(profile: DocumentProfile) -> str:
    """Decide page_type from profile signals.

    Decision logic:
        High line-height variance overrides the line count. A page with
        13 lines whose heights vary wildly (cv > 0.7) is almost certainly
        a diagram whose rows-of-elements are being counted as text lines,
        NOT a 13-paragraph text page. galib1.jpg is the canonical example
        — 13 "lines" detected, but each is a row of diagram boxes, not a
        row of text.

        Use:
            line_height_cv > 0.8         => figure-dominant (very mixed)
            line_height_cv > 0.6 and
              estimated_lines < 12       => figure-dominant
            estimated_lines >= 8         => text-dominant
            estimated_lines <= 5         => figure-dominant
            otherwise                     => mixed
    """
    cv = profile.line_height_cv
    n = profile.estimated_lines

    if cv > 0.8:
        return "figure-dominant"
    if cv > 0.6 and n < 12:
        return "figure-dominant"
    if n >= 8:
        return "text-dominant"
    if n <= 5:
        return "figure-dominant"
    return "mixed"


@dataclass
class ADEResult:
    regions: List[Dict[str, Any]]
    strategy: str  # yolo | xycut | whole_page
    profile: DocumentProfile
    page_type: str  # text-dominant | figure-dominant | mixed
    # Images produced inside detect(), carried so downstream callers crop
    # from the SAME pixels detection used (coords are valid on both):
    #   image     -> deskewed page.
    #   det_image -> preprocessed page (ghost_clean) detection ran on
    image: Optional[Image.Image] = None
    det_image: Optional[Image.Image] = None
    validations: Dict[str, ValidationResult] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def used_fallback(self) -> bool:
        return self.strategy == "whole_page"

    def is_figure_dominant(self) -> bool:
        return self.page_type == "figure-dominant"

    def summary(self) -> str:
        return (
            f"ADEResult(strategy={self.strategy}, "
            f"page_type={self.page_type}, "
            f"n_regions={len(self.regions)}, "
            f"~{self.profile.estimated_lines} lines)"
        )


class ADEAgent:
    """Strategy orchestrator. The class run.py instantiates."""

    def __init__(
        self,
        debug: bool = False,
        preprocess: bool = True,
        deskew: bool = True,
        detection_mode: str = "ghost_clean",
        backend: str = "yolo",
        consolidate: bool = False,
    ):
        """
        Args:
            debug:           Verbose logs.
            preprocess:      Apply intensity preprocessing before detection.
            deskew:          Auto-rotate the image to remove camera skew.
                             Bbox coordinates remain valid for the rotated
                             image; the rotated image is what gets returned
                             via ADEResult and used downstream.
            detection_mode:  Which preprocessing mode to feed to detectors.
                             'ghost_clean' (recommended) eliminates ghost
                             text from reverse pages via Otsu-based
                             masking. 'photocopy' is gentler, preserves
                             stroke softness for OCR but does not remove
                             ghosts. 'none' disables preprocessing.
            backend:         Which deep detector to use.
                             'yolo'  -> DocLayout-YOLO (default).
                             'surya' -> Surya's layout model. Requires
                                        `pip install surya-ocr`. Trained on
                                        more diverse content but still
                                        printed-document biased.
        """
        self.debug = debug
        self.preprocess = preprocess
        self.deskew_enabled = deskew
        self.detection_mode = detection_mode
        self.backend = backend
        self.consolidate = consolidate

        if backend not in ("yolo", "surya", "florence"):
            raise ValueError(
                f"Unknown backend {backend!r}. "
                f"Choose 'yolo', 'surya', or 'florence'."
            )

        self._detector = None

    def _log(self, msg: str) -> None:
        if self.debug:
            print(msg)

    def _detection_image(self, image: Image.Image) -> Image.Image:
        """Return the image to feed to detectors. Same dimensions as input."""
        if not self.preprocess:
            return image
        from pipeline.vlm_preprocess import vlm_preprocess

        return vlm_preprocess(image, mode=self.detection_mode)

    def _run_deep(self, det_image, profile, timings, validations):
        if self._detector is None:
            self._detector = YOLODetector()
        t = time.time()
        regions = self._detector.detect(det_image)
        regions = apply_nms(regions, iou_threshold=0.55)
        regions = drop_contained(regions)
        regions = merge_text_columns(regions)
        regions = sort_reading_order(regions)
        timings[f"{self.backend}_ms"] = (time.time() - t) * 1000
        val = validate(regions, profile)
        validations[self.backend] = val
        self._log(f"[ade] {self.backend.upper()}: " f"{len(regions)} regions -> {val}")
        return (self.backend, regions, val)

    def _run_whitespace(self, det_image, profile, timings, validations):
        from pipeline.ade.whitespace import whitespace_detect

        t = time.time()
        regions = whitespace_detect(det_image, profile)
        regions = merge_text_columns(regions)
        regions = sort_reading_order(regions)
        timings["whitespace_ms"] = (time.time() - t) * 1000
        val = validate(regions, profile)
        validations["whitespace"] = val
        self._log(f"[ade] Whitespace: {len(regions)} regions -> {val}")
        return ("whitespace", regions, val)

    def _run_xycut(self, det_image, profile, timings, validations):
        t = time.time()
        regions = xycut_detect(det_image, profile)
        regions = merge_text_columns(regions)
        regions = sort_reading_order(regions)
        timings["xycut_ms"] = (time.time() - t) * 1000
        val = validate(regions, profile)
        validations["xycut"] = val
        self._log(f"[ade] XY-cut: {len(regions)} regions -> {val}")
        return ("xycut", regions, val)

    def detect(self, image: Image.Image) -> ADEResult:
        timings: Dict[str, float] = {}
        validations: Dict[str, ValidationResult] = {}

        # 0. Deskew (rotate to straighten). Applied before profiling so
        # all downstream coordinates are relative to the straightened image.
        if self.deskew_enabled:
            t = time.time()
            from pipeline.vlm_preprocess import deskew

            image, angle_applied = deskew(image)
            timings["deskew_ms"] = (time.time() - t) * 1000
            if abs(angle_applied) > 0.01:
                self._log(
                    f"[ade] Deskew: rotated by {-angle_applied:+.2f}° "
                    f"({timings['deskew_ms']:.0f} ms)"
                )

        # 1. Profile
        t = time.time()
        profile = profile_document(image)
        timings["profile_ms"] = (time.time() - t) * 1000
        page_type = _page_type(profile)
        self._log(f"[ade] {profile} | page_type={page_type}")

        # 2. Detection image (preprocessed if enabled)
        t = time.time()
        det_image = self._detection_image(image)
        timings["preprocess_ms"] = (time.time() - t) * 1000
        if self.preprocess:
            self._log(
                f"[ade] Preprocessing applied " f"({timings['preprocess_ms']:.0f} ms)"
            )

        order = ["whitespace", "xycut"]
        self._log(
            f"[ade] Strategy order (fixed): {' -> '.join(order)} "
            f"[page_type={page_type}, not used for routing]"
        )

        runners = {
            "deep": self._run_deep,
            "whitespace": self._run_whitespace,
            "xycut": self._run_xycut,
        }

        # 4. Run strategies in order; first to pass the validation gate wins.
        for key in order:
            strat_name, regions, val = runners[key](
                det_image, profile, timings, validations
            )
            if val.is_good:
                if self.consolidate:
                    t = time.time()
                    regions = consolidate_regions(
                        det_image, regions, profile, debug=self.debug
                    )
                    timings["consolidate_ms"] = (time.time() - t) * 1000
                return ADEResult(
                    regions=regions,
                    strategy=strat_name,
                    profile=profile,
                    page_type=page_type,
                    image=image,
                    det_image=det_image,
                    validations=validations,
                    timings_ms=timings,
                )

        # 5. Final fallback
        self._log(f"[ade] All strategies failed -> whole_page fallback.")
        return ADEResult(
            regions=whole_page_region((profile.width, profile.height)),
            strategy="whole_page",
            profile=profile,
            page_type=page_type,
            image=image,
            det_image=det_image,
            validations=validations,
            timings_ms=timings,
        )

    @staticmethod
    def make_fallback_region(image_size):
        return whole_page_region(image_size)
