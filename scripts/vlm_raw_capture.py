"""
scripts/vlm_raw_capture.py
Capture the RAW whole-page VLM transcription for FAIR baseline scoring.

Why this exists:
    The production pipeline wraps the whole-page output in a degenerate-guard
    (_has_repetition_loop etc.) tuned for short region crops. On long outputs
    (dense math, Markdown tables, list-heavy pages) that guard FALSE-POSITIVES
    and replaces a valid transcription with an image -> zero text. That is a
    reasonable deliverable policy but it unfairly zeroes the baseline's
    RECOGNITION score. For the hybrid-vs-whole-page comparison we score the
    baseline on what the model actually recognized, i.e. the raw output, with
    the guard bypassed.

    Scoring the baseline raw while scoring hybrid as-is is CONSERVATIVE: it
    gives the baseline full credit and leaves hybrid's own minor fallbacks in
    place, so it does not stack the deck toward the hypothesis.

Output:
    <out>/<stem>.json  -- one Page text region per page, in the schema
    scripts/evaluate.py reads (content.text). Reuses the pipeline; modifies
    nothing.

Usage (project root). A directory arg is expanded to its *.png:
    python -m scripts.vlm_raw_capture data/eval --out out_vlm_raw
or explicit files:
    python -m scripts.vlm_raw_capture data/eval/t3.png data/eval/t6.png --out out_vlm_raw
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import sys

from pipeline.input_handler import load_input
from pipeline.ade import ADEAgent
from pipeline.figure_mask import extract_figures
from pipeline.ocr_qwen import QwenOCREngine


def build_ade() -> ADEAgent:
    try:
        return ADEAgent(debug=False, backend="yolo", consolidate=True)
    except TypeError:
        return ADEAgent(debug=False, backend="yolo")


def expand_images(args_images):
    paths = []
    for a in args_images:
        p = Path(a)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.png")))
        else:
            paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files or a directory")
    ap.add_argument("--out", default="out_vlm_raw")
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    args = ap.parse_args(argv)

    images = expand_images(args.images)
    if not images:
        raise SystemExit("No images found.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ade = build_ade()
    qwen = QwenOCREngine(model_key="qwen3-vl-8b", do_preprocess=False,
                         max_new_tokens=args.max_new_tokens)

    for img_path in images:
        pages = load_input(img_path)
        page_dicts = []
        for pi, image in enumerate(pages):
            res = ade.detect(image)
            page_image = res.image if res.image is not None else image
            det_image = res.det_image if res.det_image is not None else page_image
            regions = res.regions
            if res.used_fallback():
                vlm_input = det_image
            else:
                vlm_input, _figs = extract_figures(
                    det_image, regions, crop_source=page_image
                )
            raw = qwen.extract_region(vlm_input)["raw"]
            w, h = page_image.size
            page_dicts.append({
                "page_number": pi + 1,
                "image_size": [w, h],
                "regions": [{
                    "region_id": f"p{pi + 1}_r0",
                    "detector_type": "Page",
                    "type": "Text",
                    "bbox": [0, 0, w, h],
                    "score": 1.0,
                    "content": {"text": raw, "script": "unknown",
                                "engine": "qwen-raw"},
                    "used_fallback": False,
                }],
            })
        doc = {"source": img_path.name, "schema_version": "0.1",
               "pages": page_dicts}
        (out / f"{img_path.stem}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        nchars = sum(len(pp["regions"][0]["content"]["text"]) for pp in page_dicts)
        print(f"[raw] {img_path.stem}: {nchars} chars -> {out}/{img_path.stem}.json")

    print(f"[raw] done -> {out}/")


if __name__ == "__main__":
    main(sys.argv[1:])
