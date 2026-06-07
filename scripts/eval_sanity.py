"""
scripts/eval_sanity.py
Read-only audit of pipeline JSON outputs before you build ground truth.

Flags, per page and per arm:
    - description leaks: regions where the VLM described the image instead of
      transcribing it (e.g. "there is no discernible text...", "the image
      shows..."). These leak into the text output and inflate CER.
    - empty regions: text-bearing regions with no real content.
    - text character counts and image-fallback counts, so you can spot a page
      that silently produced almost nothing.

This does NOT run the model and does NOT modify anything. It only reads.

The detector here is intentionally BROADER than the pipeline's locked refusal
regex: in an audit, a false positive just means you eyeball one extra region,
which is cheap. Do not copy this pattern back into the pipeline.

Usage (project root):
    python -m scripts.eval_sanity --dirs out_hybrid out_vlm
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import re

DESC_LEAK = re.compile(
    r"(there (is|are) no \w+ text"
    r"|no (discernible|visible|readable|legible) text"
    r"|the (image|content|region|figure) (shows|appears|depicts|contains|is a|is an)"
    r"|this (image|region|figure) (shows|appears|depicts|contains)"
    r"|appears to be (a |an )?(diagram|figure|drawing|chart|graph|illustration|sketch|image|photo)"
    r"|i (cannot|can'?t|am unable|'m unable|'m sorry)"
    r"|unable to (read|transcribe|process|provide))",
    re.IGNORECASE,
)


def region_text(content: dict):
    """Return the text a region contributes to scoring, or None if image-only."""
    c = content or {}
    if c.get("text"):
        return c["text"]
    if "parts" in c:
        return "\n".join(
            p.get("content", "")
            for p in c["parts"]
            if p.get("type") in ("text", "formula") and p.get("content")
        )
    if c.get("latex"):
        return c["latex"]
    return None  # image-only region


def audit_doc(doc: dict):
    total = leaks = empties = img = chars = 0
    leak_rows = []
    for pg in doc.get("pages", []):
        for r in pg.get("regions", []):
            total += 1
            t = region_text(r.get("content", {}))
            if t is None:
                img += 1
                continue
            chars += len(t)
            if len(t.strip()) < 2:
                empties += 1
            if DESC_LEAK.search(t):
                leaks += 1
                leak_rows.append(
                    (r.get("detector_type"), r.get("type"), t.strip()[:100])
                )
    return {
        "total": total, "leaks": leaks, "empties": empties,
        "img": img, "chars": chars, "leak_rows": leak_rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True,
                    help="pipeline output dirs to audit (e.g. out_hybrid out_vlm)")
    ap.add_argument("--show-leaks", action="store_true", default=True,
                    help="print the leaking region text (default on)")
    args = ap.parse_args(argv)

    grand_leaks = 0
    for d in args.dirs:
        dp = Path(d)
        print(f"\n==== {d} ====")
        print(f"{'page':<7}{'regions':<9}{'img':<5}{'chars':<7}{'leaks':<7}{'empty':<6}")
        for jp in sorted(dp.glob("*.json")):
            if jp.name.endswith(".partial.json"):
                continue
            doc = json.loads(jp.read_text(encoding="utf-8"))
            a = audit_doc(doc)
            flag = "  <-- CHECK" if (a["leaks"] or a["empties"]) else ""
            print(f"{jp.stem:<7}{a['total']:<9}{a['img']:<5}{a['chars']:<7}"
                  f"{a['leaks']:<7}{a['empties']:<6}{flag}")
            if args.show_leaks:
                for dt, ty, prev in a["leak_rows"]:
                    print(f"        leak [{dt}->{ty}]: {prev!r}")
            grand_leaks += a["leaks"]

    print(f"\n[audit] total description-leak regions across all dirs: {grand_leaks}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
