"""
scripts/make_gt_seed.py
Seed ground-truth transcription files from pipeline JSON output so you
CORRECT text instead of typing each page from a blank file.

Methodology warning (read this):
    Seeding the reference from a system's own output biases the reference
    toward that system. You MUST hand-correct every line against the
    original image so the reference reflects the handwriting, not the model.
    Because the hybrid and whole-page arms use the SAME Qwen model, a shared
    seed is roughly equally favorable to both, so the RELATIVE comparison
    stays fair; but absolute CER will be optimistic unless you correct
    exhaustively. For maximum rigor, transcribe blind instead and do not use
    this script. Disclose whichever method you used in the report.

Usage (from project root):
    python -m scripts.make_gt_seed --from out_vlm --out data/eval/gt_text
    # then open each data/eval/gt_text/<stem>.txt and fix it against the page

This mirrors evaluate.flatten_doc_text exactly, so the seed is the same text
the harness will later score.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json


def flatten_doc_text(doc) -> str:
    out = []
    for page in doc.get("pages", []):
        regions = sorted(
            page.get("regions", []),
            key=lambda r: (r["bbox"][1], r["bbox"][0]),
        )
        for r in regions:
            c = r.get("content", {}) or {}
            if c.get("text"):
                out.append(c["text"])
            elif "parts" in c:
                for p in c["parts"]:
                    if p.get("type") in ("text", "formula") and p.get("content"):
                        out.append(p["content"])
            elif c.get("latex"):
                out.append(c["latex"])
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="src", required=True,
                    help="dir of pipeline <stem>.json (e.g. out_vlm)")
    ap.add_argument("--out", required=True,
                    help="dir to write <stem>.txt seeds (e.g. data/eval/gt_text)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite existing .txt seeds (default: skip them)")
    args = ap.parse_args(argv)

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n = 0
    for jp in sorted(src.glob("*.json")):
        if jp.name.endswith(".partial.json"):
            continue
        tp = out / f"{jp.stem}.txt"
        if tp.exists() and not args.overwrite:
            print(f"[seed] skip {tp.name} (exists)")
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        tp.write_text(flatten_doc_text(doc), encoding="utf-8")
        print(f"[seed] wrote {tp.name}")
        n += 1
    print(f"[seed] {n} file(s) written. Now hand-correct each against the image.")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
