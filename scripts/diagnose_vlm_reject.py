"""
scripts/diagnose_vlm_reject.py
Diagnose WHY the whole-page VLM arm produced no text on certain pages.

It re-runs the exact whole-page path (ADE deskew/ghost-clean + figure masking
+ Qwen at the whole-page token budget) and prints, per page:
    - the RAW model output (first ~1500 chars), and
    - which degenerate-guard condition (if any) fired on it.

This tells you whether each rejection was justified (the model really did emit
a hallucinated/repetition wall) or a FALSE POSITIVE (a valid transcription the
guard wrongly discarded). That distinction decides whether the hybrid-vs-VLM
comparison is fair.

It imports the pipeline's own guard functions and engine; it does NOT modify
the pipeline. Needs the GPU.

Usage (project root):
    python -m scripts.diagnose_vlm_reject data/eval/t3.png data/eval/t6.png ^
        data/eval/t7.png data/eval/t11.png data/eval/t13.png
"""

from __future__ import annotations
from pathlib import Path
import argparse
import sys

from pipeline.input_handler import load_input
from pipeline.ade import ADEAgent
from pipeline.figure_mask import extract_figures
from pipeline.ocr_qwen import QwenOCREngine
from pipeline.run_hybrid import (
    _is_degenerate_output,
    _has_repetition_loop,
    _BAD_VLM_PATTERN,
    _LATEX_WALL_PATTERN,
)


def guard_verdict(raw: str) -> str:
    reasons = []
    if _BAD_VLM_PATTERN.search(raw):
        reasons.append("refusal-phrase")
    wall = bool(_LATEX_WALL_PATTERN.search(raw))
    loop = _has_repetition_loop(raw)
    if len(raw) > 180 and wall and loop:
        reasons.append("latex-wall+repetition")
    if loop:
        reasons.append("repetition-loop")
    rejected = _is_degenerate_output(raw)
    tag = "REJECTED" if rejected else "PASSES (would keep text)"
    return f"{tag}  reasons=[{', '.join(reasons) if reasons else 'none'}]"


def build_engine(max_new_tokens: int) -> QwenOCREngine:
    return QwenOCREngine(
        model_key="qwen3-vl-8b",
        do_preprocess=False,
        max_new_tokens=max_new_tokens,
    )


def build_ade() -> ADEAgent:
    try:
        return ADEAgent(debug=False, backend="yolo", consolidate=True)
    except TypeError:
        return ADEAgent(debug=False, backend="yolo")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="eval page image paths")
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--chars", type=int, default=1500,
                    help="how many chars of raw output to print")
    args = ap.parse_args(argv)

    ade = build_ade()
    qwen = build_engine(args.max_new_tokens)

    for img_path in args.images:
        pages = load_input(Path(img_path))
        for pi, image in enumerate(pages):
            res = ade.detect(image)
            page_image = res.image if res.image is not None else image
            det_image = res.det_image if res.det_image is not None else page_image
            regions = res.regions

            if res.used_fallback():
                vlm_input = det_image
                masked = "no (fallback: whole page, no masking)"
            else:
                vlm_input, figs = extract_figures(
                    det_image, regions, crop_source=page_image
                )
                masked = f"yes ({len(figs)} figure(s) masked)"

            out = qwen.extract_region(vlm_input)
            raw = out["raw"]

            print("=" * 74)
            print(f"{img_path}  page {pi + 1}")
            print(f"  regions={len(regions)}  figures_masked={masked}  "
                  f"raw_len={len(raw)}")
            print(f"  GUARD: {guard_verdict(raw)}")
            print("-" * 74)
            print(raw[:args.chars])
            print("=" * 74)
            print()


if __name__ == "__main__":
    main(sys.argv[1:])
