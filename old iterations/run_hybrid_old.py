"""
run_hybrid.py
End-to-end entry point with figure-aware VLM processing.

Architectural change vs previous version:
    Previously, in fallback mode (layout detection unreliable) we sent the
    whole page to the VLM, which then emitted [FIGURE] markers inline that
    we had no way to render properly.

    Now, BEFORE the VLM call, we always run the layout detector to find
    Figure/Table regions specifically. Those regions are:
        1. Extracted as separate image crops, sorted top-to-bottom.
        2. Masked to white in a copy of the page used for VLM input.
        3. Inserted back into the output as image regions at the end.

    The VLM never sees figures, so it never emits sentinel markers. Figures
    appear as actual image embeds in the HTML, not text placeholders.

Three operating modes (CLI flags):
    Default (classical):  TrOCR + Tesseract + Pix2Tex, per-region routing.
    --vlm:                Qwen-VL full-page transcription with figure masking.
    --hybrid:             Region-guided hybrid routing: ADE regions + Qwen/OCR/Pix2Tex.
"""

from __future__ import annotations
import argparse
import re
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

from PIL import Image

from pipeline.input_handler import load_input
from pipeline.ocr_qwen import (
    TABLE_REGION_PROMPT,
    TEXT_REGION_PROMPT,
    MIXED_REGION_PROMPT,
    FORMULA_REGION_PROMPT,
)
from pipeline.preprocess import preprocess_page
from pipeline.ade import ADEAgent, ADEResult
from pipeline.line_segment import extract_line_crops
from pipeline.ocr import OCREngine
from pipeline.output_html import build_html, _img_to_data_uri
from pipeline.output_json import build_document, build_page, make_region_id, write_json
from pipeline.output_markdown import write_markdown
from pipeline.figure_mask import extract_figures

# ─────────────────────── Text-meaningfulness heuristic ─────────────────────

_ALPHA_PATTERN = re.compile(r"[a-zA-Z\u0980-\u09FF]")
_WORD_PATTERN = re.compile(r"[a-zA-Z\u0980-\u09FF]{2,}")

TEXT_TYPES = {"PlainText", "Text", "Title", "List"}
FIGURE_TYPES = {"Figure"}
TABLE_TYPES = {"Table"}
FORMULA_TYPES = {"IsolateFormula", "FormulaCaption"}
MIXED_TYPES = {"Mixed"}
IMAGE_ONLY_TYPES = {"Abandon", "FigureCaption", "TableCaption", "TableFootnote"}


def is_meaningful_text(
    text: str, min_chars: int = 10, min_alpha_ratio: float = 0.50, min_words: int = 2
) -> bool:
    if not text:
        return False
    stripped = re.sub(r"\s+", "", text)
    if len(stripped) < min_chars:
        return False
    alpha_count = len(_ALPHA_PATTERN.findall(stripped))
    if (alpha_count / len(stripped)) < min_alpha_ratio:
        return False
    words = _WORD_PATTERN.findall(text)
    if len(words) < min_words:
        return False
    return True


# ─────────────────────────── Classical region routing ──────────────────────


def route_region_classical(
    region_img: Image.Image, ocr: OCREngine, detector_type: str, detector_score: float
) -> Dict[str, Any]:
    debug: Dict[str, Any] = {}
    formula_candidate = (
        detector_type in ("IsolateFormula", "Figure", "FormulaCaption")
        or detector_score < 0.30
    )

    if formula_candidate:
        latex = ocr.try_formula(region_img)
        debug["formula_first_attempt"] = latex[:60] if latex else None
        if latex and len(latex.strip()) >= 5:
            return {"type": "Formula", "content": {"latex": latex}, "_debug": debug}

    line_crops = extract_line_crops(region_img)
    debug["n_lines"] = len(line_crops)

    if line_crops:
        line_results = [ocr.ocr_line(lc) for lc in line_crops]
        full_text = "\n".join(r["text"] for r in line_results).strip()
        debug["text_preview"] = full_text[:60]

        if is_meaningful_text(full_text):
            scripts = [r["script"] for r in line_results]
            engines = sorted({r["engine"] for r in line_results})
            dominant_script = (
                max(set(scripts), key=scripts.count) if scripts else "unknown"
            )
            return {
                "type": "Text",
                "content": {
                    "text": full_text,
                    "script": dominant_script,
                    "engine": "+".join(engines),
                    "n_lines": len(line_crops),
                },
                "_debug": debug,
            }

    if not formula_candidate:
        latex = ocr.try_formula(region_img)
        debug["latex_fallback"] = latex[:60] if latex else None
        if latex and len(latex.strip()) >= 5:
            return {"type": "Formula", "content": {"latex": latex}, "_debug": debug}

    return {
        "type": "Image",
        "content": {
            "image": _img_to_data_uri(region_img),
            "caption": "Unrecognized region",
        },
        "_debug": debug,
    }


# ─────────────────────────── VLM region routing ────────────────────────────


def route_region_vlm(
    region_img: Image.Image, qwen, prompt: Optional[str] = None
) -> Dict[str, Any]:
    """Single VLM call per region. Returns a Mixed region with parts."""
    debug: Dict[str, Any] = {}
    result = qwen.extract_region(region_img, prompt=prompt)
    parts = result["parts"]
    debug["raw_preview"] = result["raw"][:120]
    debug["n_parts"] = len(parts)

    # If the model only said [FIGURE] or [EMPTY] (single sentinel response),
    # fall back to embedding the original crop as an image.
    if len(parts) == 1 and parts[0]["type"] in ("figure", "empty", "error"):
        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img),
                "caption": f"Unrecognized region ({parts[0]['type']})",
            },
            "_debug": debug,
        }

    # Single text or single formula: emit as flat region.
    if len(parts) == 1:
        p = parts[0]
        if p["type"] == "text" and p["content"]:
            return {
                "type": "Text",
                "content": {
                    "text": p["content"],
                    "script": _quick_script(p["content"]),
                    "engine": "qwen",
                    "n_lines": p["content"].count("\n") + 1,
                },
                "_debug": debug,
            }
        if p["type"] == "formula":
            return {
                "type": "Formula",
                "content": {"latex": p["content"]},
                "_debug": debug,
            }

    # Multi-part: emit Mixed region preserving order.
    # Note: any 'figure' parts that slip through (e.g. if Qwen emits
    # [FIGURE] inline despite our masking) are dropped from parts here.
    # They were already pre-extracted by figure_mask in fallback mode.
    cleaned_parts = [
        p for p in parts if p["type"] in ("text", "formula") and p.get("content")
    ]
    if cleaned_parts:
        return {
            "type": "Mixed",
            "content": {
                "parts": cleaned_parts,
                "engine": "qwen",
            },
            "_debug": debug,
        }

    # Nothing usable
    return {
        "type": "Image",
        "content": {
            "image": _img_to_data_uri(region_img),
            "caption": "Unrecognized region",
        },
        "_debug": debug,
    }


def _quick_script(text: str) -> str:
    bangla = len(re.findall(r"[\u0980-\u09FF]", text))
    latin = len(re.findall(r"[a-zA-Z]", text))
    if bangla > latin:
        return "bangla"
    if latin > 0:
        return "english"
    return "unknown"


def _crop_with_padding(
    image: Image.Image,
    bbox: List[int],
    pad: int = 18,
    fill: tuple = (255, 255, 255),
) -> Image.Image:
    """
    Crop a region with white padding.

    If the padded bbox goes outside the page, create a white canvas and
    paste the available page crop into it. This avoids clipping edge text.
    """
    x1, y1, x2, y2 = bbox
    w, h = image.size

    px1 = max(0, x1 - pad)
    py1 = max(0, y1 - pad)
    px2 = min(w, x2 + pad)
    py2 = min(h, y2 + pad)

    crop = image.crop((px1, py1, px2, py2)).convert("RGB")

    left_extra = max(0, pad - x1)
    top_extra = max(0, pad - y1)
    right_extra = max(0, (x2 + pad) - w)
    bottom_extra = max(0, (y2 + pad) - h)

    if left_extra or top_extra or right_extra or bottom_extra:
        canvas = Image.new(
            "RGB",
            (
                crop.width + left_extra + right_extra,
                crop.height + top_extra + bottom_extra,
            ),
            fill,
        )
        canvas.paste(crop, (left_extra, top_extra))
        return canvas

    return crop


def _make_image_region(
    page_number: int,
    region_index: int,
    detector_type: str,
    bbox: List[int],
    score: float,
    crop: Image.Image,
    caption: str = "Detected image region",
    used_fallback: bool = False,
    is_figure: bool = False,
) -> Dict[str, Any]:
    return {
        "region_id": make_region_id(page_number, region_index),
        "detector_type": detector_type,
        "type": "Image",
        "bbox": bbox,
        "score": score,
        "content": {
            "image": _img_to_data_uri(crop),
            "caption": caption,
        },
        "used_fallback": used_fallback,
        "is_figure": is_figure,
    }


def route_region_hybrid(
    region_img_display: Image.Image,
    region_img_vlm: Image.Image,
    detector_type: str,
    detector_score: float,
    qwen: Optional[Any],
    ocr: Optional[OCREngine],
    prefer_qwen_for_text: bool = True,
) -> Dict[str, Any]:
    """
    Region-wise hybrid routing.

    display crop:
        natural-looking crop from deskewed original page.
        Use for image embedding.

    VLM crop:
        crop from ghost_clean / detection image.
        Use for Qwen transcription.

    Routing policy:
        - Figure: preserve as image.
        - Table: Qwen region transcription.
        - Mixed: Qwen region transcription.
        - Formula: Pix2Tex first, Qwen fallback.
        - Text: Qwen or classical OCR depending on prefer_qwen_for_text.
    """
    debug: Dict[str, Any] = {
        "detector_type": detector_type,
        "detector_score": detector_score,
    }

    # 1. Preserve figures as images. Do not OCR them.
    if detector_type in FIGURE_TYPES:
        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img_display),
                "caption": f"Detected {detector_type}",
            },
            "is_figure": True,
            "_debug": debug,
        }

    # 2. Tables and mixed regions are better handled by VLM.
    if detector_type in TABLE_TYPES:
        if qwen is not None:
            routed = route_region_vlm(region_img_vlm, qwen, prompt=TABLE_REGION_PROMPT)
            routed["_debug"]["hybrid_route"] = "qwen_table"
            return routed

        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img_display),
                "caption": f"Unprocessed {detector_type}",
            },
            "_debug": debug,
        }

    if detector_type in MIXED_TYPES:
        if qwen is not None:
            routed = route_region_vlm(region_img_vlm, qwen, prompt=MIXED_REGION_PROMPT)
            routed["_debug"]["hybrid_route"] = "qwen_mixed"
            return routed

        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img_display),
                "caption": f"Unprocessed {detector_type}",
            },
            "_debug": debug,
        }
    # 3. Formula-like regions: Pix2Tex first, Qwen fallback.
    if detector_type in FORMULA_TYPES:
        if qwen is not None:
            routed = route_region_vlm(
                region_img_vlm, qwen, prompt=FORMULA_REGION_PROMPT
            )
            routed["_debug"]["hybrid_route"] = "qwen_formula_first"
            return routed

    if ocr is not None:
        latex = ocr.try_formula(region_img_display)
        debug["pix2tex"] = latex[:80] if latex else None
        if latex and len(latex.strip()) >= 5:
            return {
                "type": "Formula",
                "content": {"latex": latex.strip()},
                "_debug": debug,
            }

    _BAD_VLM_PATTERN = re.compile(
        r"(sorry|cannot|can't|unable|no readable text|not readable|not visible|"
        r"image shows|appears to be)",
        re.IGNORECASE,
    )

    def _vlm_text_length(routed: Dict[str, Any]) -> int:
        content = routed.get("content", {}) or {}

        if "text" in content:
            return len((content.get("text") or "").strip())

        if "parts" in content:
            return sum(
                len((p.get("content") or "").strip())
                for p in content.get("parts", [])
                if p.get("type") in ("text", "formula")
            )

        if "latex" in content:
            return len((content.get("latex") or "").strip())

        return 0

    def _is_poor_vlm_result(routed: Dict[str, Any], min_chars: int = 3) -> bool:
        raw = routed.get("_debug", {}).get("raw_preview", "")
        if _BAD_VLM_PATTERN.search(raw):
            return True
        if routed.get("type") == "Image":
            return True
        return _vlm_text_length(routed) < min_chars

    # 4. Text-like regions.
    if detector_type in TEXT_TYPES:
        if prefer_qwen_for_text and qwen is not None:
            routed = route_region_vlm(region_img_vlm, qwen, prompt=TEXT_REGION_PROMPT)

            if _is_poor_vlm_result(routed):
                retry = route_region_vlm(region_img_display, qwen)
                retry["_debug"]["hybrid_route"] = "qwen_text_retry_display"
                return retry

            routed["_debug"]["hybrid_route"] = "qwen_text"
            return routed

        if ocr is not None:
            routed = route_region_classical(
                region_img_display,
                ocr,
                detector_type=detector_type,
                detector_score=detector_score,
            )
            routed["_debug"]["hybrid_route"] = "classical_text"
            return routed

        if qwen is not None:
            routed = route_region_vlm(region_img_vlm, qwen)
            routed["_debug"]["hybrid_route"] = "qwen_text_fallback"
            return routed

    # 5. Captions/unknown/abandon: try Qwen if available, otherwise image.
    if qwen is not None:
        routed = route_region_vlm(region_img_vlm, qwen)
        routed["_debug"]["hybrid_route"] = "qwen_unknown"
        return routed

    return {
        "type": "Image",
        "content": {
            "image": _img_to_data_uri(region_img_display),
            "caption": f"Unrecognized {detector_type}",
        },
        "_debug": debug,
    }


# ─────────────────────────── Figure region builder ─────────────────────────


def _make_figure_region(
    page_number: int, figure_idx_offset: int, figure_info: Dict[str, Any]
) -> Dict[str, Any]:
    """Wrap an extracted figure crop into a region dict for the output."""
    return {
        "region_id": make_region_id(page_number, figure_idx_offset),
        "detector_type": figure_info["detector_type"],
        "type": "Image",
        "bbox": figure_info["bbox"],
        "score": figure_info["score"],
        "content": {
            "image": _img_to_data_uri(figure_info["crop"]),
            "caption": f"Detected {figure_info['detector_type']}",
        },
        "used_fallback": False,
        "is_figure": True,
    }


# ─────────────────────────── Per-page processing ───────────────────────────


def process_page(
    page_idx: int,
    image: Image.Image,
    ade: ADEAgent,
    ocr: Optional[OCREngine],
    qwen: Optional[Any],
    use_vlm: bool,
    use_hybrid: bool = False,
    debug: bool = False,
) -> Dict[str, Any]:

    page_number = page_idx + 1
    print(f"\n[page {page_number}] size={image.size}")

    t0 = time.time()
    ade_result = ade.detect(image)
    regions = ade_result.regions
    print(
        f"[page {page_number}] ADE: strategy={ade_result.strategy}, "
        f"page_type={ade_result.page_type}, "
        f"{len(regions)} regions ({time.time() - t0:.1f}s)"
    )

    used_fallback = ade_result.used_fallback()

    # Use the images detect() actually worked on. Region coordinates are
    # valid on BOTH (deskew happens inside detect; preprocessing is
    # intensity-only, same dimensions):
    #   page_image -> deskewed original. Display + Figure crops (natural look).
    #   det_image  -> ghost_clean page. VLM text crops (Qwen reads print best).
    # This also fixes the prior bug where regions were in deskewed coords but
    # crops were taken from the un-deskewed original.
    page_image = ade_result.image if ade_result.image is not None else image
    det_image = ade_result.det_image if ade_result.det_image is not None else page_image

    # Pre-extract figures whenever ADE produced a trusted layout (not in
    # whole_page fallback). Figures are MASKED out of the ghost_clean page
    # sent to the VLM, but CROPPED from the deskewed original so embedded
    # diagrams keep their natural grayscale instead of a binarized look.
    vlm_input_image = det_image
    figures: List[Dict[str, Any]] = []
    if use_vlm and not used_fallback:
        vlm_input_image, figures = extract_figures(
            det_image, regions, crop_source=page_image
        )
        if figures:
            print(
                f"[page {page_number}] Extracted {len(figures)} figure(s); "
                f"masked from VLM input."
            )

    if debug:
        for idx, r in enumerate(regions):
            print(
                f"  raw region {idx:02d}: type={r['type']:<16} "
                f"score={r['score']:.2f}  bbox={r['bbox']}"
            )

    regions_out: List[Dict[str, Any]] = []

    if use_hybrid:
        # ── Hybrid region-wise path ─────────────────────────────────────
        # ADE/whitespace remains the owner of document structure.
        # Each detected region is routed independently to Qwen, classical OCR,
        # Pix2Tex, or image preservation.

        for idx, region in enumerate(regions):
            x1, y1, x2, y2 = region["bbox"]
            bbox = [x1, y1, x2, y2]
            detector_type = region["type"]
            detector_score = region["score"]

            crop_display = _crop_with_padding(page_image, bbox, pad=12)
            crop_vlm = _crop_with_padding(det_image, bbox, pad=18)

            routed = route_region_hybrid(
                region_img_display=crop_display,
                region_img_vlm=crop_vlm,
                detector_type=detector_type,
                detector_score=detector_score,
                qwen=qwen,
                ocr=ocr,
                prefer_qwen_for_text=True,
            )

            if debug:
                print(
                    f"  hybrid region {idx:02d}: "
                    f"detector={detector_type:<16} "
                    f"-> decided={routed['type']:<8} "
                    f"route={routed.get('_debug', {}).get('hybrid_route', '-')}"
                )

            regions_out.append(
                {
                    "region_id": make_region_id(page_number, idx),
                    "detector_type": detector_type,
                    "type": routed["type"],
                    "bbox": bbox,
                    "score": detector_score,
                    "content": routed["content"],
                    "used_fallback": used_fallback,
                    "is_figure": routed.get("is_figure", False),
                }
            )

        regions_out.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        return build_page(page_number, page_image.size, regions_out)

    if use_vlm:
        # ── Whole-page VLM path ─────────────────────────────────────────
        # Figures were already masked out of vlm_input_image above. Send
        # the ENTIRE figure-masked, preprocessed page to the VLM in ONE
        # call so it keeps full spatial context and reading order.
        # Fragmenting the page into per-region crops (the previous
        # behavior) starved the model of context and dropped large amounts
        # of text. The region detector's job here is to find and remove
        # FIGURES, not to slice the text into pieces.
        for fig_idx, fig in enumerate(figures):
            regions_out.append(_make_figure_region(page_number, fig_idx, fig))

        t_vlm = time.time()
        routed = route_region_vlm(vlm_input_image, qwen)
        print(
            f"[page {page_number}] VLM transcribed full page "
            f"({time.time() - t_vlm:.1f}s)"
        )
        if debug:
            print(f"  raw preview: {routed['_debug'].get('raw_preview', '')}")

        # The transcription is one body region. Give it the bounding box of
        # all non-figure regions so that, after sorting by y, figures land
        # above/below the body at their detected vertical positions.
        fig_bboxes = {tuple(f["bbox"]) for f in figures}
        text_boxes = [r["bbox"] for r in regions if tuple(r["bbox"]) not in fig_bboxes]
        if text_boxes:
            bx1 = min(b[0] for b in text_boxes)
            by1 = min(b[1] for b in text_boxes)
            bx2 = max(b[2] for b in text_boxes)
            by2 = max(b[3] for b in text_boxes)
        else:
            bx1, by1, bx2, by2 = 0, 0, page_image.size[0], page_image.size[1]

        regions_out.append(
            {
                "region_id": make_region_id(page_number, len(figures)),
                "detector_type": "Page",
                "type": routed["type"],
                "bbox": [bx1, by1, bx2, by2],
                "score": 1.0,
                "content": routed["content"],
                "used_fallback": used_fallback,
            }
        )
    else:
        # ── Classical per-region path (unchanged) ───────────────────────
        for idx, region in enumerate(regions):
            x1, y1, x2, y2 = region["bbox"]
            crop = page_image.crop((x1, y1, x2, y2))
            routed = route_region_classical(
                crop,
                ocr,
                detector_type=region["type"],
                detector_score=region["score"],
            )
            if debug:
                print(
                    f"  region {idx:02d}  detector={region['type']:<16} "
                    f"-> decided={routed['type']:<8} "
                    f"lines={routed['_debug'].get('n_lines', '-')}"
                )
            regions_out.append(
                {
                    "region_id": make_region_id(page_number, idx),
                    "detector_type": region["type"],
                    "type": routed["type"],
                    "bbox": [x1, y1, x2, y2],
                    "score": region["score"],
                    "content": routed["content"],
                    "used_fallback": used_fallback,
                }
            )

    # Sort by y-coordinate so figures appear in their natural document order
    regions_out.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    return build_page(page_number, page_image.size, regions_out)


# ─────────────────────────── Top-level orchestration ───────────────────────


def run(
    input_path: str,
    out_dir: str = "outputs",
    use_cuda: bool = True,
    enable_bangla: bool = True,
    enable_pix2tex: bool = True,
    do_preprocess: bool = False,
    debug: bool = False,
    use_vlm: bool = False,
    vlm_model: str = "qwen3-vl-8b",
    use_hybrid: bool = False,
    vlm_preprocess: bool = True,
    vlm_max_pixels: int = 1280 * 28 * 28,
    ade_backend: str = "yolo",
) -> Dict[str, str]:

    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    basename = input_path.stem

    mode = (
        f"Hybrid Region VLM-OCR ({vlm_model})"
        if use_hybrid
        else (
            f"VLM Full Page ({vlm_model})"
            if use_vlm
            else "Classical (TrOCR + Tesseract + Pix2Tex)"
        )
    )
    print("\n=== Layout-Aware Multilingual Note Digitization ===")
    print(f"Mode   : {mode}")
    print(f"Input  : {input_path}")
    print(f"Output : {out_dir}/{basename}.{{html,json}}")

    pages = load_input(input_path)
    print(f"[input] {len(pages)} page(s) loaded.")

    if do_preprocess:
        pages = [preprocess_page(p, do_deskew=True, do_clahe=True) for p in pages]

    ade = ADEAgent(debug=debug, backend=ade_backend)

    ocr = None
    qwen = None

    if use_vlm or use_hybrid:
        from pipeline.ocr_qwen import QwenOCREngine

        # Full-page VLM needs a larger generation budget. Hybrid mode sends
        # smaller region crops, so use a lower budget to reduce latency and
        # memory pressure.
        qwen = QwenOCREngine(
            model_key=vlm_model,
            do_preprocess=False,
            max_pixels=vlm_max_pixels,
            max_new_tokens=1536 if use_hybrid else 3072,
        )

    if (not use_vlm) or use_hybrid:
        ocr = OCREngine(
            use_cuda=use_cuda,
            enable_bangla=enable_bangla,
            enable_pix2tex=enable_pix2tex,
        )

    page_dicts: List[Dict[str, Any]] = []
    for idx, page_img in enumerate(pages):
        page_dicts.append(
            process_page(
                idx,
                page_img,
                ade,
                ocr,
                qwen,
                use_vlm=use_vlm,
                use_hybrid=use_hybrid,
                debug=debug,
            )
        )

    document = build_document(source=str(input_path.name), pages=page_dicts)

    html_path = out_dir / f"{basename}.html"
    json_path = out_dir / f"{basename}.json"
    md_path = out_dir / f"{basename}.md"

    html_str = build_html(document, title=basename)
    html_path.write_text(html_str, encoding="utf-8")
    write_json(document, str(json_path))
    write_markdown(document, str(md_path), title=basename)

    print(f"\n[done] HTML -> {html_path}")
    print(f"[done] JSON -> {json_path}")
    print(f"[done] MD   -> {md_path}")
    return {"html": str(html_path), "json": str(json_path), "md": str(md_path)}


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", help="Path to image or PDF")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument(
        "--no-bangla", action="store_true", help="(classical) skip Bangla routing"
    )
    p.add_argument("--no-pix2tex", action="store_true", help="(classical) skip Pix2Tex")
    p.add_argument("--preprocess", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument(
        "--vlm",
        action="store_true",
        help="Use full-page VLM (Qwen) instead of classical OCR",
    )
    p.add_argument(
        "--hybrid",
        action="store_true",
        help="Use region-guided hybrid routing: ADE regions + Qwen/OCR/Pix2Tex per region",
    )
    p.add_argument(
        "--vlm-model",
        default="qwen3-vl-8b",
        choices=["qwen2.5-vl-3b", "qwen3-vl-4b", "qwen3-vl-8b"],
    )
    p.add_argument(
        "--no-vlm-preprocess",
        action="store_true",
        help="Disable VLM-targeted preprocessing",
    )
    p.add_argument(
        "--vlm-max-pixels",
        type=int,
        default=1280 * 28 * 28,
        help="Cap on input vision tokens. Lower if OOM. "
        "Default: 1003520 (~1280*28*28).",
    )
    p.add_argument(
        "--ade-backend",
        default="yolo",
        choices=["yolo", "surya", "florence"],
        help="ADE deep-detector backend. yolo (default) uses "
        "DocLayout-YOLO. surya uses Surya layout model "
        "(requires `pip install surya-ocr`). florence uses "
        "Microsoft Florence-2 (requires `pip install transformers timm`).",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    run(
        input_path=args.input,
        out_dir=args.out_dir,
        use_cuda=not args.no_cuda,
        enable_bangla=not args.no_bangla,
        enable_pix2tex=not args.no_pix2tex,
        do_preprocess=args.preprocess,
        debug=args.debug,
        use_vlm=args.vlm,
        use_hybrid=args.hybrid,
        vlm_model=args.vlm_model,
        vlm_preprocess=not args.no_vlm_preprocess,
        vlm_max_pixels=args.vlm_max_pixels,
        ade_backend=args.ade_backend,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
