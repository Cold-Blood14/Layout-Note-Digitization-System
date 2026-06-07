"""
debug_ade.py
Single-image or batch ADE debugger. No OCR, no VLM.

Produces a folder of PNG visualizations per input page, plus a text
trace, so you can iterate on layout-detection quality without running
the full pipeline.

For each input image, the script:

    1. Renders the original image.
    2. Generates multiple preprocessing variants
       (none, light, default, aggressive) and saves each.
    3. Saves a side-by-side comparison of all variants.
    4. For each variant: runs the full ADE stack
       (profile -> YOLO -> validate; XY-cut -> validate) and saves:
            - <variant>_profile.txt
            - <variant>_yolo.png         YOLO detections drawn
            - <variant>_xycut.png        XY-cut detections drawn
            - <variant>_chosen.png       whichever strategy passed
    5. Writes a master trace.txt summarizing each variant's outcome.

PDFs are supported — each page becomes its own output folder.

Usage:
    python scripts/debug_ade.py path/to/image.jpg
    python scripts/debug_ade.py path/to/notes.pdf
    python scripts/debug_ade.py path/to/dir/
    python scripts/debug_ade.py image.jpg --variants default,aggressive
    python scripts/debug_ade.py image.jpg --out-dir my_debug_out

Layout: outputs/debug/<image_basename>[/page_N]/
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

from PIL import Image

from pipeline.input_handler import load_input
from pipeline.vlm_preprocess import vlm_preprocess, MODES as PREP_MODES
from pipeline.visualize import draw_regions, stack_horizontally
from pipeline.ade.profiler import profile_document, DocumentProfile
from pipeline.ade.detectors import YOLODetector, xycut_detect, whole_page_region
from pipeline.ade.post import (
    apply_nms,
    drop_contained,
    merge_text_columns,
    sort_reading_order,
)
from pipeline.ade.validator import validate, ValidationResult

SUPPORTED_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
SUPPORTED_PDF = {".pdf"}


# ─────────────────────── Per-variant ADE run ────────────────────────────


def run_ade_variant(
    image: Image.Image, yolo: YOLODetector, skip_xycut: bool = False
) -> Dict[str, Any]:
    """Run the full ADE stack on one preprocessed image.

    Returns a dict with:
        profile, yolo_regions, yolo_validation,
        whitespace_regions, whitespace_validation,
        xycut_regions, xycut_validation,
        chosen_strategy, chosen_regions, timings_ms
    """
    timings = {}

    # Profile
    t = time.time()
    profile = profile_document(image)
    timings["profile_ms"] = (time.time() - t) * 1000

    # YOLO (or active deep backend — variable named yolo for legacy reasons)
    t = time.time()
    yolo_regions = yolo.detect(image)
    yolo_regions = apply_nms(yolo_regions, iou_threshold=0.55)
    yolo_regions = drop_contained(yolo_regions)
    yolo_regions = merge_text_columns(yolo_regions)
    yolo_regions = sort_reading_order(yolo_regions)
    timings["yolo_ms"] = (time.time() - t) * 1000
    yolo_val = validate(yolo_regions, profile)

    # Whitespace recursive XY-cut (new primary classical strategy)
    t = time.time()
    from pipeline.ade.whitespace import whitespace_detect

    ws_regions = whitespace_detect(image, profile)
    ws_regions = merge_text_columns(ws_regions)
    ws_regions = sort_reading_order(ws_regions)
    timings["whitespace_ms"] = (time.time() - t) * 1000
    ws_val = validate(ws_regions, profile)

    # Linear XY-cut (older fallback, kept for comparison)
    if skip_xycut:
        xy_regions, xy_val = [], None
        timings["xycut_ms"] = 0.0
    else:
        t = time.time()
        xy_regions = xycut_detect(image, profile)
        xy_regions = merge_text_columns(xy_regions)
        xy_regions = sort_reading_order(xy_regions)
        timings["xycut_ms"] = (time.time() - t) * 1000
        xy_val = validate(xy_regions, profile)
    # Decide chosen strategy (mirrors agent.py: whitespace first, always).
    # page_type kept for the trace only — NOT used for routing. See the
    # comment in agent.detect() for why line_height_cv routing was removed.
    from pipeline.ade.agent import _page_type

    page_type = _page_type(profile)

    order = [
        ("whitespace", ws_regions, ws_val),
        ("yolo", yolo_regions, yolo_val),
        ("xycut", xy_regions, xy_val),
    ]

    chosen_strategy = "whole_page"
    chosen_regions = whole_page_region((profile.width, profile.height))
    for name, regions, val in order:
        if val is not None and val.is_good:
            chosen_strategy, chosen_regions = name, regions
            break

    return {
        "profile": profile,
        "yolo_regions": yolo_regions,
        "yolo_validation": yolo_val,
        "whitespace_regions": ws_regions,
        "whitespace_validation": ws_val,
        "xycut_regions": xy_regions,
        "xycut_validation": xy_val,
        "chosen_strategy": chosen_strategy,
        "chosen_regions": chosen_regions,
        "timings_ms": timings,
    }


# ─────────────────────── Output writing ─────────────────────────────────


def _profile_text(profile: DocumentProfile) -> str:
    return (
        f"DocumentProfile\n"
        f"  width x height : {profile.width} x {profile.height}\n"
        f"  aspect_ratio   : {profile.aspect_ratio:.3f}\n"
        f"  ink_density    : {profile.ink_density:.2%}\n"
        f"  est. lines     : {profile.estimated_lines}\n"
        f"  line_height_cv : {profile.line_height_cv:.2f}\n"
        f"  est. columns   : {profile.estimated_columns}\n"
        f"  skew_angle_deg : {profile.skew_angle_deg:.2f}\n"
        f"  contrast (std) : {profile.contrast:.1f}\n"
        f"  uniform_bg     : {profile.has_uniform_bg}\n"
    )


def write_page_debug(
    page_image: Image.Image,
    page_dir: Path,
    variants: List[str],
    detector,
    skip_xycut: bool,
    deskew_enabled: bool = True,
    backend: str = "yolo",
) -> Dict[str, Any]:
    """Process one page through all preprocessing variants. Returns summary."""
    page_dir.mkdir(parents=True, exist_ok=True)

    # Save original
    page_image.save(page_dir / "00_original.png")

    # Apply deskew before anything else (or skip).
    if deskew_enabled:
        from pipeline.vlm_preprocess import deskew as _deskew

        deskewed, applied_angle = _deskew(page_image)
        if abs(applied_angle) > 0.01:
            deskewed.save(page_dir / "00b_deskewed.png")
        working_image = deskewed
    else:
        applied_angle = 0.0
        working_image = page_image

    # Build all preprocessing variants
    preprocessed: Dict[str, Image.Image] = {}
    for mode in variants:
        preprocessed[mode] = vlm_preprocess(working_image, mode=mode)
        preprocessed[mode].save(page_dir / f"01_prep_{mode}.png")

    # Side-by-side comparison
    comparison = stack_horizontally(
        [working_image] + [preprocessed[m] for m in variants],
        labels=[f"working (deskew={applied_angle:+.2f}°)"]
        + [f"prep:{m}" for m in variants],
    )
    comparison.save(page_dir / "02_prep_compare.png")

    # Per-variant ADE
    summary_lines: List[str] = []
    summary_lines.append(f"Image: {page_dir.name}")
    summary_lines.append(f"Deskew applied: {applied_angle:+.2f}°")
    summary_lines.append(f"Backend: {backend}")
    summary_lines.append(f"Variants: {', '.join(variants)}")
    summary_lines.append("")

    for mode in variants:
        result = run_ade_variant(preprocessed[mode], detector, skip_xycut=skip_xycut)
        prof = result["profile"]
        deep_val = result["yolo_validation"]  # field name retained for compat
        xy_val = result["xycut_validation"]

        # Profile text
        (page_dir / f"{mode}_profile.txt").write_text(
            _profile_text(prof), encoding="utf-8"
        )

        # Deep-detector visualization (drawn on preprocessed image)
        deep_img = draw_regions(preprocessed[mode], result["yolo_regions"])
        deep_img.save(page_dir / f"{mode}_{backend}.png")

        # Whitespace recursive XY-cut visualization
        ws_img = draw_regions(preprocessed[mode], result["whitespace_regions"])
        ws_img.save(page_dir / f"{mode}_whitespace.png")

        # Linear XY-cut visualization
        if not skip_xycut:
            xy_img = draw_regions(preprocessed[mode], result["xycut_regions"])
            xy_img.save(page_dir / f"{mode}_xycut.png")

        # Chosen visualization (drawn on working image for accurate coords)
        chosen_img = draw_regions(preprocessed[mode], result["chosen_regions"])
        chosen_img.save(page_dir / f"{mode}_chosen.png")

        # Summary
        summary_lines.append(f"--- variant: {mode} ---")
        summary_lines.append(_profile_text(prof).rstrip())
        summary_lines.append("")
        summary_lines.append(
            f"{backend.upper():5s} ({len(result['yolo_regions']):2d} regions, "
            f"{result['timings_ms']['yolo_ms']:.0f} ms) -> {deep_val}"
        )
        for i, r in enumerate(result["yolo_regions"]):
            summary_lines.append(
                f"    {backend.upper()}[{i:02d}] type={r['type']:<14} "
                f"score={r['score']:.2f}  bbox={r['bbox']}"
            )

        ws_val = result["whitespace_validation"]
        summary_lines.append(
            f"WS    ({len(result['whitespace_regions']):2d} regions, "
            f"{result['timings_ms']['whitespace_ms']:.0f} ms) -> {ws_val}"
        )
        for i, r in enumerate(result["whitespace_regions"]):
            reasons = r.get("classify_reasons", [])
            summary_lines.append(
                f"    WS[{i:02d}]   type={r['type']:<14} "
                f"conf={r.get('classify_confidence', 1.0):.2f}  "
                f"bbox={r['bbox']}"
            )
            if reasons:
                summary_lines.append(f"             reason: {'; '.join(reasons)}")

        if xy_val is not None:
            summary_lines.append(
                f"XY    ({len(result['xycut_regions']):2d} regions, "
                f"{result['timings_ms']['xycut_ms']:.0f} ms) -> {xy_val}"
            )
            for i, r in enumerate(result["xycut_regions"]):
                reasons = r.get("classify_reasons", [])
                summary_lines.append(
                    f"    XY[{i:02d}]   type={r['type']:<14} "
                    f"conf={r.get('classify_confidence', 1.0):.2f}  "
                    f"bbox={r['bbox']}"
                )
                if reasons:
                    summary_lines.append(f"             reason: {'; '.join(reasons)}")
        summary_lines.append(
            f"CHOSEN strategy: {result['chosen_strategy']} "
            f"({len(result['chosen_regions'])} regions)"
        )
        summary_lines.append("")

    # Write master trace
    (page_dir / "trace.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    return {"variants": variants, "page_dir": str(page_dir)}


# ─────────────────────── Orchestration ──────────────────────────────────


def debug_input(
    input_path: Path,
    out_root: Path,
    variants: List[str],
    skip_xycut: bool,
    deskew_enabled: bool = True,
    backend: str = "yolo",
) -> List[Path]:
    """Process one input file (image or PDF). Returns list of page dirs."""
    pages = load_input(input_path)
    basename = input_path.stem
    out_dirs: List[Path] = []

    print(f"\n=== {input_path.name} ({len(pages)} page(s)) ===")
    print(f"    detector backend: {backend}")

    # One shared detector instance across all variants/pages (load once)
    if backend == "yolo":
        detector = YOLODetector()
    # elif backend == "surya":
    #     from pipeline.ade.surya_detector import SuryaLayoutDetector

    #     detector = SuryaLayoutDetector()
    # elif backend == "florence":
    #     from pipeline.ade.florence_detector import FlorenceLayoutDetector

    #     detector = FlorenceLayoutDetector()
    else:
        raise ValueError(f"Unknown backend {backend!r}")
    detector._ensure_loaded()

    for i, page in enumerate(pages):
        if len(pages) == 1:
            page_dir = out_root / basename
        else:
            page_dir = out_root / basename / f"page_{i+1:03d}"
        print(f"  page {i+1}/{len(pages)} -> {page_dir}")
        write_page_debug(
            page,
            page_dir,
            variants,
            detector,
            skip_xycut,
            deskew_enabled=deskew_enabled,
            backend=backend,
        )
        out_dirs.append(page_dir)

    return out_dirs


def iter_inputs(target: Path) -> List[Path]:
    """If target is a directory, return all supported files. Else just [target]."""
    if target.is_dir():
        files = []
        for ext_set in (SUPPORTED_IMG, SUPPORTED_PDF):
            for ext in ext_set:
                files.extend(sorted(target.glob(f"*{ext}")))
                files.extend(sorted(target.glob(f"*{ext.upper()}")))
        return files
    return [target]


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", help="Path to image, PDF, or directory")
    p.add_argument(
        "--out-dir",
        default="outputs/debug",
        help="Root output directory (default: outputs/debug)",
    )
    p.add_argument(
        "--variants",
        default="none,photocopy,ghost_clean",
        help=f"Comma-separated list. Options: {','.join(PREP_MODES)}. "
        f"Default: 'none,photocopy,ghost_clean'",
    )
    p.add_argument(
        "--no-deskew",
        action="store_true",
        help="Skip deskew step (otherwise applied before detection)",
    )
    p.add_argument(
        "--skip-xycut",
        action="store_true",
        help="Skip XY-cut detection (faster, YOLO only)",
    )
    p.add_argument(
        "--backend",
        default="yolo",
        choices=["yolo", "surya", "florence"],
        help="Deep-detector backend. yolo (default) = DocLayout-YOLO. "
        "surya = Surya layout model (requires "
        "`pip install surya-ocr`). florence = Microsoft "
        "Florence-2 (requires `pip install transformers timm`).",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    target = Path(args.input)
    if not target.exists():
        sys.exit(f"Input not found: {target}")

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in PREP_MODES:
            sys.exit(f"Unknown variant {v!r}. Options: {', '.join(PREP_MODES)}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    inputs = iter_inputs(target)
    if not inputs:
        sys.exit(f"No supported files found in {target}")

    print(f"Backend:  {args.backend}")
    print(f"Variants: {variants}")
    print(f"Output:   {out_root}")
    print(f"Inputs:   {len(inputs)} file(s)")

    for f in inputs:
        debug_input(
            f,
            out_root,
            variants,
            skip_xycut=args.skip_xycut,
            deskew_enabled=not args.no_deskew,
            backend=args.backend,
        )

    print(f"\nAll done. Outputs at: {out_root}")


if __name__ == "__main__":
    main(sys.argv[1:])
