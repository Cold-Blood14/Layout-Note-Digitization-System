"""
scripts/evaluate.py
Evaluation harness for the Layout-Aware Multilingual Note Digitization
System. Computes the metrics the proposal commits to — CER, WER (recognition)
and IoU / precision / recall (layout) — against a FIXED, hand-annotated
evaluation set, and emits a results table comparing one or more system
configurations (e.g. hybrid vs whole-page VLM).

This reads PIPELINE OUTPUT JSON; it does not run the model. So you first run
the pipeline over the eval images (each mode into its own output dir), then
point this script at those dirs. Evaluation needs no GPU and is fast.

────────────────────────────── expected layout ──────────────────────────────

  data/eval/
    images/        <stem>.jpg ...        (the frozen eval pages)
    gt_text/       <stem>.txt ...        (hand transcription, reading order)
    gt_regions/    <stem>.json ...       (OPTIONAL, hand-labeled boxes)

  Ground-truth region JSON (one per page), absolute pixel coords:
    {
      "image_size": [width, height],
      "regions": [
        {"bbox": [x1, y1, x2, y2], "type": "Text"},
        {"bbox": [x1, y1, x2, y2], "type": "Figure"},
        ...
      ]
    }
  Alternatively pass a single Roboflow/COCO export via --coco.

  System output (produced by run_hybrid.py with --out-dir per mode):
    out_hybrid/<stem>.json
    out_vlm/<stem>.json

────────────────────────────────── usage ────────────────────────────────────

  # 1. run the pipeline over the eval images, one mode per dir, deskew OFF
  #    (see the coordinate-frame note below).
  python run_hybrid.py data/eval/images/p01.jpg --hybrid --out-dir out_hybrid
  python run_hybrid.py data/eval/images/p01.jpg --vlm    --out-dir out_vlm
  ...

  # 2. evaluate
  python -m scripts.evaluate \
      --gt-text data/eval/gt_text \
      --gt-regions data/eval/gt_regions \
      --system hybrid=out_hybrid \
      --system vlm=out_vlm \
      --region-system hybrid \
      --out outputs/eval

──────────────────────── coordinate-frame caveat (read) ─────────────────────

Region IoU is only meaningful if predicted boxes and ground-truth boxes live
in the SAME coordinate frame. The pipeline deskews by default, which rotates
the image and shifts box coordinates, while you labeled the ORIGINAL image in
Roboflow. For the region evaluation, run the pipeline with deskew disabled so
predicted coords match the originals you labeled (or label the deskewed
images). If the GT image_size differs from the system image_size, this script
rescales GT boxes by the dimension ratio, which handles a resized labeling
copy but NOT rotation. CER/WER are unaffected by this.
"""

from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import argparse
import csv
import json
import sys

from scripts.eval_metrics import (
    normalize_text,
    cer_counts,
    wer_counts,
    rate,
    match_boxes,
    precision_recall_f1,
    HAVE_RAPIDFUZZ,
)


# ─────────────────────────── loading helpers ───────────────────────────


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def flatten_doc_text(doc: Dict[str, Any]) -> str:
    """Concatenate all text-bearing region content across pages, in reading
    order. Image-only regions (figures) contribute no text and are skipped,
    so the reference should likewise contain only text (diagram LABELS count
    as text; the figure itself does not).
    """
    out: List[str] = []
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
            # image-only regions: no text contribution
    return "\n".join(out)


def predicted_boxes(doc: Dict[str, Any],
                    exclude_detector_types=("Page", "Error")
                    ) -> List[List[float]]:
    """All predicted region boxes across pages, excluding the whole-page
    body region (vlm mode) and synthetic error regions.
    """
    boxes: List[List[float]] = []
    for page in doc.get("pages", []):
        for r in page.get("regions", []):
            if r.get("detector_type") in exclude_detector_types:
                continue
            boxes.append([float(v) for v in r["bbox"]])
    return boxes


def system_image_size(doc: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    pages = doc.get("pages", [])
    if pages and "image_size" in pages[0]:
        w, h = pages[0]["image_size"]
        return int(w), int(h)
    return None


# Ground-truth region loaders -------------------------------------------------


def load_gt_regions_dir(gt_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load per-stem GT region JSON files -> {stem: {"size", "boxes"}}."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in sorted(gt_dir.glob("*.json")):
        data = _load_json(p)
        size = data.get("image_size")
        boxes = [
            ([float(v) for v in r["bbox"]], r.get("type"))
            for r in data.get("regions", [])
        ]
        out[p.stem] = {
            "size": (int(size[0]), int(size[1])) if size else None,
            "boxes": boxes,
        }
    return out


def load_gt_regions_coco(coco_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load a COCO/Roboflow export -> {stem: {"size", "boxes"}}.

    COCO bbox is [x, y, w, h]; converted to [x1, y1, x2, y2] here.
    """
    data = _load_json(coco_path)
    cats = {c["id"]: c.get("name") for c in data.get("categories", [])}
    images = {
        img["id"]: {
            "stem": Path(img["file_name"]).stem,
            "size": (int(img.get("width", 0)), int(img.get("height", 0))),
        }
        for img in data.get("images", [])
    }
    out: Dict[str, Dict[str, Any]] = {}
    for img in images.values():
        out.setdefault(img["stem"], {"size": img["size"], "boxes": []})
    for ann in data.get("annotations", []):
        img = images.get(ann["image_id"])
        if not img:
            continue
        x, y, w, h = ann["bbox"]
        box = [float(x), float(y), float(x + w), float(y + h)]
        out[img["stem"]]["boxes"].append((box, cats.get(ann.get("category_id"))))
    return out


def _scale_boxes(boxes: List[Tuple[List[float], Any]],
                 gt_size: Optional[Tuple[int, int]],
                 sys_size: Optional[Tuple[int, int]]
                 ) -> List[Tuple[List[float], Any]]:
    """Rescale GT boxes to the system image size if the two differ (handles a
    resized labeling copy; does NOT correct rotation/deskew)."""
    if not gt_size or not sys_size or gt_size == sys_size:
        return boxes
    sx = sys_size[0] / gt_size[0]
    sy = sys_size[1] / gt_size[1]
    scaled = []
    for (x1, y1, x2, y2), t in boxes:
        scaled.append(([x1 * sx, y1 * sy, x2 * sx, y2 * sy], t))
    return scaled


# ─────────────────────────── evaluation core ───────────────────────────


def _iter_system_jsons(sys_dir: Path):
    """Yield (stem, path) for a system's output JSON, supporting both the flat
    layout (<dir>/<stem>.json) and the per-image-folder layout produced by
    run_hybrid.py (<dir>/<stem>/<stem>.json). Partial crash-recovery files are
    skipped. Flat wins if a stem somehow appears in both."""
    seen = set()
    for p in list(sys_dir.glob("*.json")) + list(sys_dir.glob("*/*.json")):
        if p.name.endswith(".partial.json") or p.stem in seen:
            continue
        seen.add(p.stem)
        yield p.stem, p


def _resolve_doc(sys_dir: Path, stem: str) -> Path:
    """Locate a system's JSON for one stem across flat and nested layouts."""
    flat = sys_dir / f"{stem}.json"
    if flat.exists():
        return flat
    nested = sys_dir / stem / f"{stem}.json"
    if nested.exists():
        return nested
    for p in sorted(sys_dir.glob(f"*/{stem}.json")):
        if not p.name.endswith(".partial.json"):
            return p
    return flat  # nonexistent -> _load_json raises a clear error


def find_stems(gt_text_dir: Path, systems: Dict[str, Path]) -> List[str]:
    """Stems present in gt_text AND in every system dir (so comparisons are
    over the same pages)."""
    gt_stems = {p.stem for p in gt_text_dir.glob("*.txt")}
    common = set(gt_stems)
    for d in systems.values():
        common &= {stem for stem, _ in _iter_system_jsons(d)}
    return sorted(common)


def evaluate_ocr(stems: List[str],
                 gt_text_dir: Path,
                 systems: Dict[str, Path],
                 norm_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """CER/WER per stem and corpus micro-average, per system."""
    rows: List[Dict[str, Any]] = []
    totals = {lbl: {"cd": 0, "cl": 0, "wd": 0, "wl": 0} for lbl in systems}

    for stem in stems:
        ref_raw = (gt_text_dir / f"{stem}.txt").read_text(encoding="utf-8")
        ref = normalize_text(ref_raw, **norm_kwargs)
        row: Dict[str, Any] = {"stem": stem, "ref_chars": len(ref)}
        for lbl, sdir in systems.items():
            doc = _load_json(_resolve_doc(sdir, stem))
            hyp = normalize_text(flatten_doc_text(doc), **norm_kwargs)
            cd, cl = cer_counts(ref, hyp)
            wd, wl = wer_counts(ref, hyp)
            row[f"{lbl}_cer"] = rate(cd, cl)
            row[f"{lbl}_wer"] = rate(wd, wl)
            t = totals[lbl]
            t["cd"] += cd; t["cl"] += cl; t["wd"] += wd; t["wl"] += wl
        rows.append(row)

    corpus = {}
    for lbl, t in totals.items():
        corpus[lbl] = {
            "cer": rate(t["cd"], t["cl"]),
            "wer": rate(t["wd"], t["wl"]),
        }
    return {"rows": rows, "corpus": corpus}


def evaluate_regions(stems: List[str],
                     gt_regions: Dict[str, Dict[str, Any]],
                     sys_dir: Path,
                     iou_thr: float) -> Dict[str, Any]:
    """IoU/precision/recall per stem and corpus, for one system's boxes."""
    rows: List[Dict[str, Any]] = []
    tot = {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0, "iou_n": 0}

    for stem in stems:
        if stem not in gt_regions:
            continue
        doc = _load_json(_resolve_doc(sys_dir, stem))
        sys_size = system_image_size(doc)
        gt_entry = gt_regions[stem]
        gt = _scale_boxes(gt_entry["boxes"], gt_entry["size"], sys_size)
        gt_boxes = [b for b, _ in gt]
        pred = predicted_boxes(doc)

        m = match_boxes(gt_boxes, pred, iou_thr=iou_thr)
        p, r, f = precision_recall_f1(m["tp"], m["fp"], m["fn"])
        mean_iou = (sum(m["matched_ious"]) / len(m["matched_ious"])
                    if m["matched_ious"] else 0.0)
        rows.append({
            "stem": stem, "n_gt": len(gt_boxes), "n_pred": len(pred),
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "precision": p, "recall": r, "f1": f, "mean_iou": mean_iou,
        })
        tot["tp"] += m["tp"]; tot["fp"] += m["fp"]; tot["fn"] += m["fn"]
        tot["iou_sum"] += sum(m["matched_ious"]); tot["iou_n"] += len(m["matched_ious"])

    p, r, f = precision_recall_f1(tot["tp"], tot["fp"], tot["fn"])
    corpus = {
        "precision": p, "recall": r, "f1": f,
        "mean_iou": tot["iou_sum"] / tot["iou_n"] if tot["iou_n"] else 0.0,
        "tp": tot["tp"], "fp": tot["fp"], "fn": tot["fn"],
    }
    return {"rows": rows, "corpus": corpus}


# ─────────────────────────── reporting ─────────────────────────────────


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def write_ocr_report(ocr: Dict[str, Any], labels: List[str], out_dir: Path) -> str:
    head = ["page", "ref_chars"]
    for lbl in labels:
        head += [f"{lbl} CER", f"{lbl} WER"]
    lines = ["## Recognition (CER / WER — lower is better)", "",
             "| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(head)) + "|"]
    for row in ocr["rows"]:
        cells = [row["stem"], str(row["ref_chars"])]
        for lbl in labels:
            cells += [_fmt(row[f"{lbl}_cer"]), _fmt(row[f"{lbl}_wer"])]
        lines.append("| " + " | ".join(cells) + " |")
    corpus_cells = ["CORPUS (micro-avg)", ""]
    for lbl in labels:
        corpus_cells += [_fmt(ocr["corpus"][lbl]["cer"]), _fmt(ocr["corpus"][lbl]["wer"])]
    lines.append("| " + " | ".join(corpus_cells) + " |")

    # CSV
    with open(out_dir / "ocr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for row in ocr["rows"]:
            rec = [row["stem"], row["ref_chars"]]
            for lbl in labels:
                rec += [row[f"{lbl}_cer"], row[f"{lbl}_wer"]]
            w.writerow(rec)
        crec = ["CORPUS", ""]
        for lbl in labels:
            crec += [ocr["corpus"][lbl]["cer"], ocr["corpus"][lbl]["wer"]]
        w.writerow(crec)
    return "\n".join(lines)


def write_region_report(reg: Dict[str, Any], label: str, iou_thr: float,
                        out_dir: Path) -> str:
    head = ["page", "n_gt", "n_pred", "TP", "FP", "FN",
            "precision", "recall", "f1", "mean_iou"]
    lines = [f"## Layout detection ({label}, IoU >= {iou_thr})", "",
             "| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(head)) + "|"]
    for row in reg["rows"]:
        lines.append("| " + " | ".join([
            row["stem"], str(row["n_gt"]), str(row["n_pred"]),
            str(row["tp"]), str(row["fp"]), str(row["fn"]),
            _fmt(row["precision"]), _fmt(row["recall"]),
            _fmt(row["f1"]), _fmt(row["mean_iou"]),
        ]) + " |")
    c = reg["corpus"]
    lines.append("| " + " | ".join([
        "CORPUS", "", "", str(c["tp"]), str(c["fp"]), str(c["fn"]),
        _fmt(c["precision"]), _fmt(c["recall"]), _fmt(c["f1"]), _fmt(c["mean_iou"]),
    ]) + " |")

    with open(out_dir / "regions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for row in reg["rows"]:
            w.writerow([row[k] for k in
                        ("stem", "n_gt", "n_pred", "tp", "fp", "fn",
                         "precision", "recall", "f1", "mean_iou")])
        w.writerow(["CORPUS", "", "", c["tp"], c["fp"], c["fn"],
                    c["precision"], c["recall"], c["f1"], c["mean_iou"]])
    return "\n".join(lines)


# ─────────────────────────── CLI ───────────────────────────────────────


def _parse_systems(items: List[str]) -> Dict[str, Path]:
    systems: Dict[str, Path] = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--system expects label=dir, got {it!r}")
        lbl, d = it.split("=", 1)
        systems[lbl.strip()] = Path(d.strip())
    return systems


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gt-text", required=True, help="dir of <stem>.txt references")
    ap.add_argument("--system", action="append", required=True,
                    help="label=dir of pipeline JSON (repeatable)")
    ap.add_argument("--gt-regions", help="dir of per-stem GT region JSON (optional)")
    ap.add_argument("--coco", help="Roboflow/COCO export (alternative to --gt-regions)")
    ap.add_argument("--region-system",
                    help="which system label's boxes to score for regions "
                         "(default: 'hybrid' if present, else the first)")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/eval")
    # normalization
    ap.add_argument("--no-nfc", action="store_true", help="disable NFC (not advised for Bangla)")
    ap.add_argument("--lower", action="store_true", help="case-fold before scoring")
    ap.add_argument("--strip-math", action="store_true", help="drop $ / $$ delimiters")
    ap.add_argument("--strip-bullets", action="store_true", help="drop leading md bullets")
    args = ap.parse_args(argv)

    gt_text_dir = Path(args.gt_text)
    systems = _parse_systems(args.system)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    norm_kwargs = dict(
        nfc=not args.no_nfc,
        collapse_ws=True,
        lower=args.lower,
        strip_math=args.strip_math,
        strip_md_bullets=args.strip_bullets,
    )

    stems = find_stems(gt_text_dir, systems)
    if not stems:
        raise SystemExit("No common stems across gt_text and all system dirs. "
                         "Check filenames match (<stem>.txt vs <stem>.json).")

    print(f"[eval] {len(stems)} page(s); systems={list(systems)}; "
          f"rapidfuzz={'on' if HAVE_RAPIDFUZZ else 'off (pure-python DP)'}")

    sections: List[str] = [f"# Evaluation — {len(stems)} pages", ""]
    sections.append("Normalization: " + ", ".join(
        k for k, v in norm_kwargs.items() if v) + ".")
    sections.append("")

    # OCR
    labels = list(systems)
    ocr = evaluate_ocr(stems, gt_text_dir, systems, norm_kwargs)
    sections.append(write_ocr_report(ocr, labels, out_dir))
    sections.append("")
    for lbl in labels:
        c = ocr["corpus"][lbl]
        print(f"[eval] {lbl:>8}  CER={c['cer']:.4f}  WER={c['wer']:.4f}")

    # Regions (optional)
    gt_regions = None
    if args.coco:
        gt_regions = load_gt_regions_coco(Path(args.coco))
    elif args.gt_regions:
        gt_regions = load_gt_regions_dir(Path(args.gt_regions))

    if gt_regions:
        region_label = args.region_system or ("hybrid" if "hybrid" in systems else labels[0])
        if region_label not in systems:
            raise SystemExit(f"--region-system {region_label!r} not among {labels}")
        reg = evaluate_regions(stems, gt_regions, systems[region_label], args.iou_thr)
        sections.append(write_region_report(reg, region_label, args.iou_thr, out_dir))
        sections.append("")
        c = reg["corpus"]
        print(f"[eval] regions ({region_label})  P={c['precision']:.3f}  "
              f"R={c['recall']:.3f}  F1={c['f1']:.3f}  meanIoU={c['mean_iou']:.3f}")
    else:
        print("[eval] no GT regions given (--gt-regions / --coco); skipping layout eval.")

    report_path = out_dir / "results.md"
    report_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"[eval] report -> {report_path}")
    print(f"[eval] csv     -> {out_dir / 'ocr.csv'}"
          + (f", {out_dir / 'regions.csv'}" if gt_regions else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
