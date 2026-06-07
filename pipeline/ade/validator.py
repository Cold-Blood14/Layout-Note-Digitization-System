"""
validator.py
Scores a detection result against the document profile.

Key change vs previous version:
    The validator now uses profile.estimated_lines to classify a page as
    text-dominant or figure-dominant BEFORE applying its checks. A large
    Figure detection on a figure-dominant page is correct behavior, not
    a misclassification. The previous version treated all "Figure covers
    > 55%" as hard failures regardless of context — which incorrectly
    rejected accurate detections on hand-drawn diagrams.

Decision logic for a Figure/Table covering most of the page:

    text-dominant page    (estimated_lines >= TEXT_DOMINANT_LINES)
        => Figure detection is suspect; reject the strategy.
        Example: handwritten English notes where YOLO defaults to "Figure"
        because the content is out-of-distribution for its training set.

    figure-dominant page  (estimated_lines <  TEXT_DOMINANT_LINES)
        => Figure detection is plausible; accept it.
        Example: hand-drawn network diagrams, schematics, charts.

This gives the downstream pipeline a chance to actually embed the figure
as an image instead of forcing it through OCR.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any

from pipeline.ade.profiler import DocumentProfile

FIGURE_LIKE = {"Figure", "Table"}

# Above this many detected lines, the page is treated as text-dominant.
# Set conservatively — only clear text pages should hit this.
TEXT_DOMINANT_LINES = 8

# Below this many lines, the page is figure-dominant and a large
# Figure detection is accepted as correct.
FIGURE_DOMINANT_LINES = 5

# Figure area thresholds (only checked when page is text-dominant).
MAX_FIGURE_AREA_RATIO_TEXT_DOMINANT = 0.55

# Generic checks (always applied)
MAX_FIGURE_AREA_RATIO_ABSURD = 0.99  # Figure covering essentially every
# pixel is always wrong.
MIN_COVERAGE = 0.08
LARGE_SINGLE_REGION_RATIO = 0.95
HIGH_OVERLAP_RATIO = 0.30

HARD_PENALTY = 0.50
SOFT_PENALTY = 0.10


@dataclass
class ValidationResult:
    is_good: bool
    score: float
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        prefix = (
            f"OK (score={self.score:.2f})"
            if self.is_good
            else f"FAIL (score={self.score:.2f})"
        )
        parts = [prefix]
        if self.issues:
            parts.append(f"hard={'; '.join(self.issues)}")
        if self.warnings:
            parts.append(f"warn={'; '.join(self.warnings)}")
        return ", ".join(parts)


def _bbox_area(bbox) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = _bbox_area(a)
    area_b = _bbox_area(b)
    return inter / max(1, area_a + area_b - inter)


def _classify_page_type(profile: DocumentProfile) -> str:
    """text-dominant | figure-dominant | mixed (mirrors agent._page_type).

    line_height_cv overrides line count: a page with high height variance
    is figure-heavy even if many "lines" were detected (those are
    diagram rows, not text lines).
    """
    cv = profile.line_height_cv
    n = profile.estimated_lines
    if cv > 0.8:
        return "figure-dominant"
    if cv > 0.6 and n < 12:
        return "figure-dominant"
    if n >= TEXT_DOMINANT_LINES:
        return "text-dominant"
    if n <= FIGURE_DOMINANT_LINES:
        return "figure-dominant"
    return "mixed"


def validate(
    regions: List[Dict[str, Any]], profile: DocumentProfile
) -> ValidationResult:
    issues: List[str] = []
    warnings: List[str] = []
    stats: Dict[str, Any] = {"n_regions": len(regions)}

    if len(regions) == 0:
        return ValidationResult(
            is_good=False,
            score=0.0,
            issues=["No regions detected"],
            stats=stats,
        )

    page_type = _classify_page_type(profile)
    stats["page_type"] = page_type
    stats["estimated_lines"] = profile.estimated_lines

    page_area = max(1, profile.width * profile.height)
    max_overall_ratio = 0.0
    max_figure_ratio = 0.0
    total_area = 0
    for r in regions:
        a = _bbox_area(r["bbox"])
        ratio = a / page_area
        total_area += a
        max_overall_ratio = max(max_overall_ratio, ratio)
        if r["type"] in FIGURE_LIKE:
            max_figure_ratio = max(max_figure_ratio, ratio)
    coverage = total_area / page_area

    stats["max_overall_ratio"] = round(max_overall_ratio, 3)
    stats["max_figure_ratio"] = round(max_figure_ratio, 3)
    stats["coverage"] = round(coverage, 3)

    # ── Hard fails ─────────────────────────────────────────────────

    # 1. Figure covering essentially the entire page is always wrong
    #    (this is the model defaulting, not a real figure).
    if max_figure_ratio > MAX_FIGURE_AREA_RATIO_ABSURD:
        issues.append(
            f"Figure covers {max_figure_ratio:.0%} of page "
            f"(essentially entire image — default fallback by detector)"
        )

    # 2. Figure dominating a text-dominant page is suspect.
    if (
        page_type == "text-dominant"
        and max_figure_ratio > MAX_FIGURE_AREA_RATIO_TEXT_DOMINANT
    ):
        issues.append(
            f"Figure covers {max_figure_ratio:.0%} of a text-dominant page "
            f"({profile.estimated_lines} lines detected) — likely "
            f"misclassification"
        )

    # ── Soft warnings (informational only) ─────────────────────────
    if coverage < MIN_COVERAGE:
        warnings.append(f"Low coverage ({coverage:.0%})")
    if len(regions) == 1 and max_overall_ratio > LARGE_SINGLE_REGION_RATIO:
        warnings.append(f"Single region covers {max_overall_ratio:.0%}")
    n_pairs = 0
    high_overlap_pairs = 0
    for i, ri in enumerate(regions):
        for rj in regions[i + 1 :]:
            n_pairs += 1
            if _bbox_iou(ri["bbox"], rj["bbox"]) > 0.50:
                high_overlap_pairs += 1
    if n_pairs > 0:
        overlap_ratio = high_overlap_pairs / n_pairs
        stats["overlap_pair_ratio"] = round(overlap_ratio, 3)
        if overlap_ratio > HIGH_OVERLAP_RATIO:
            warnings.append(f"High pairwise overlap ({overlap_ratio:.0%})")

    score = max(0.0, 1.0 - HARD_PENALTY * len(issues) - SOFT_PENALTY * len(warnings))

    return ValidationResult(
        is_good=(len(issues) == 0),
        score=score,
        issues=issues,
        warnings=warnings,
        stats=stats,
    )
