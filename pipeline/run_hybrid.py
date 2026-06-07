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
    raw = result["raw"]
    parts = result["parts"]
    debug["raw_preview"] = raw[:120]
    debug["n_parts"] = len(parts)

    if _is_degenerate_output(raw):
        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img),
                "caption": "Rejected degenerate VLM output; original crop preserved",
            },
            "_debug": {**debug, "rejected_degenerate": True},
        }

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


# ─────────────────────── VLM output quality guards ───────────────────────

_BAD_VLM_PATTERN = re.compile(
    r"(i'?m sorry|i am sorry|i cannot (read|transcribe|provide|help)|"
    r"i can'?t (read|transcribe|provide|help)|i'?m unable to|i am unable to|"
    r"unable to (read|transcribe|process)|no readable text|"
    r"there is no (readable |legible )?text)",
    re.IGNORECASE,
)

_LATEX_WALL_PATTERN = re.compile(
    r"(\\begin\{array\}|\\scriptstyle|\\mathrm\{[^}]{40,}\}|"
    r"\\underbrace|\\overbrace|\\operatorname)",
    re.IGNORECASE,
)


def _flatten_routed_text(routed: Dict[str, Any]) -> str:
    content = routed.get("content", {}) or {}
    if "text" in content:
        return str(content.get("text") or "")
    if "latex" in content:
        return str(content.get("latex") or "")
    if "parts" in content:
        return "\n".join(
            str(p.get("content") or "")
            for p in content.get("parts", [])
            if p.get("type") in ("text", "formula")
        )
    return ""


def _has_repetition_loop(text: str) -> bool:
    """Conservative loop detector for Qwen/Pix2Tex-style degeneration."""
    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) < 120:
        return False

    # Very low diversity over a long string is almost never real notes.
    no_space = re.sub(r"\s+", "", compact)
    if len(no_space) >= 300:
        unique_ratio = len(set(no_space)) / max(1, len(no_space))
        if unique_ratio < 0.08:
            return True

    # Repeated line loop: e.g. "1 12 19 22" for dozens of lines.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 10:
        counts: Dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
        if (
            counts
            and max(counts.values()) >= 6
            and max(counts.values()) / len(lines) >= 0.35
        ):
            return True

    # Repeated token/ngram loop.
    tokens = re.findall(r"[A-Za-z0-9\u0980-\u09FF]+|\\[A-Za-z]+|[^\s]", compact)
    if len(tokens) >= 80:
        for n in (3, 4, 5):
            grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
            if not grams:
                continue
            counts: Dict[tuple, int] = {}
            for g in grams:
                counts[g] = counts.get(g, 0) + 1
            if counts and max(counts.values()) >= 12:
                return True

    return False


def _is_degenerate_output(text: str) -> bool:
    """Reject obvious hallucinated LaTeX walls/repetition loops."""
    if not text:
        return False
    if _BAD_VLM_PATTERN.search(text):
        return True

    # Long LaTeX walls with arrays/scriptstyle and repetition are the busted
    # signature seen in the generated Markdown. Short equations are allowed.
    if (
        len(text) > 180
        and _LATEX_WALL_PATTERN.search(text)
        and _has_repetition_loop(text)
    ):
        return True

    if _has_repetition_loop(text):
        return True

    return False


def _is_poor_vlm_result(routed: Dict[str, Any], min_chars: int = 3) -> bool:
    if routed.get("type") == "Image":
        return True
    text = _flatten_routed_text(routed)
    if len(text.strip()) < min_chars:
        return True
    return _is_degenerate_output(text)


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

    Important rule for output quality:
        Text-like regions should not touch Pix2Tex. Pix2Tex is only a
        last-resort fallback for explicit formula regions when Qwen is absent.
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

    # 2. Tables and mixed regions are VLM jobs.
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
            routed.setdefault("_debug", {})["hybrid_route"] = "qwen_mixed"

            if _is_poor_vlm_result(routed):
                retry = route_region_vlm(
                    region_img_display, qwen, prompt=MIXED_REGION_PROMPT
                )
                retry.setdefault("_debug", {})[
                    "hybrid_route"
                ] = "qwen_mixed_retry_display"
                if _is_poor_vlm_result(retry):
                    return {
                        "type": "Image",
                        "content": {
                            "image": _img_to_data_uri(region_img_display),
                            "caption": "Mixed region preserved as image; VLM output rejected",
                        },
                        "is_figure": False,
                        "_debug": {**debug, "hybrid_route": "mixed_image_fallback"},
                    }
                routed = retry

            content = routed.get("content", {}) or {}
            if "parts" in content:
                parts = content["parts"]
            elif content.get("text"):
                parts = [{"type": "text", "content": content["text"]}]
            elif content.get("latex"):
                parts = [{"type": "formula", "content": content["latex"]}]
            else:
                parts = []

            return {
                "type": "Mixed",
                "content": {
                    "image": _img_to_data_uri(region_img_display),
                    "parts": parts,
                    "engine": "qwen",
                },
                "is_figure": False,
                "_debug": {
                    **routed.get("_debug", {}),
                    "hybrid_route": routed.get("_debug", {}).get(
                        "hybrid_route", "qwen_mixed_with_image"
                    ),
                },
            }
        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img_display),
                "caption": f"Unprocessed {detector_type}",
            },
            "_debug": debug,
        }

    # 3. Formula-like regions: Qwen first. Pix2Tex is a fallback only if
    # Qwen is unavailable. Never let Pix2Tex process ordinary text regions.
    if detector_type in FORMULA_TYPES:
        if qwen is not None:
            routed = route_region_vlm(
                region_img_vlm, qwen, prompt=FORMULA_REGION_PROMPT
            )
            if _is_poor_vlm_result(routed):
                retry = route_region_vlm(
                    region_img_display, qwen, prompt=FORMULA_REGION_PROMPT
                )
                retry.setdefault("_debug", {})[
                    "hybrid_route"
                ] = "qwen_formula_retry_display"
                if _is_poor_vlm_result(retry):
                    return {
                        "type": "Image",
                        "content": {
                            "image": _img_to_data_uri(region_img_display),
                            "caption": "Formula region preserved as image; VLM output rejected",
                        },
                        "_debug": {**debug, "hybrid_route": "formula_image_fallback"},
                    }
                return retry
            routed.setdefault("_debug", {})["hybrid_route"] = "qwen_formula_first"
            return routed

        if ocr is not None:
            latex = ocr.try_formula(region_img_display)
            debug["pix2tex"] = latex[:80] if latex else None
            if latex and len(latex.strip()) >= 5 and not _is_degenerate_output(latex):
                return {
                    "type": "Formula",
                    "content": {"latex": latex.strip()},
                    "_debug": debug,
                }

        return {
            "type": "Image",
            "content": {
                "image": _img_to_data_uri(region_img_display),
                "caption": "Unrecognized formula region",
            },
            "_debug": debug,
        }

    # 4. Text-like regions: Qwen first. Classical OCR only if Qwen absent.
    if detector_type in TEXT_TYPES:
        if prefer_qwen_for_text and qwen is not None:
            routed = route_region_vlm(region_img_vlm, qwen, prompt=TEXT_REGION_PROMPT)

            if _is_poor_vlm_result(routed):
                retry = route_region_vlm(
                    region_img_display, qwen, prompt=TEXT_REGION_PROMPT
                )
                retry.setdefault("_debug", {})[
                    "hybrid_route"
                ] = "qwen_text_retry_display"
                if _is_poor_vlm_result(retry):
                    return {
                        "type": "Image",
                        "content": {
                            "image": _img_to_data_uri(region_img_display),
                            "caption": "Text region preserved as image; VLM output rejected",
                        },
                        "_debug": {**debug, "hybrid_route": "text_image_fallback"},
                    }
                return retry

            routed.setdefault("_debug", {})["hybrid_route"] = "qwen_text"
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
            routed = route_region_vlm(region_img_vlm, qwen, prompt=TEXT_REGION_PROMPT)
            routed["_debug"]["hybrid_route"] = "qwen_text_fallback"
            return routed

    # 5. Captions/unknown/abandon: try Qwen if available, otherwise image.
    if qwen is not None:
        routed = route_region_vlm(region_img_vlm, qwen, prompt=MIXED_REGION_PROMPT)
        routed.setdefault("_debug", {})["hybrid_route"] = "qwen_unknown"
        if _is_poor_vlm_result(routed):
            return {
                "type": "Image",
                "content": {
                    "image": _img_to_data_uri(region_img_display),
                    "caption": f"Unrecognized {detector_type}",
                },
                "_debug": {**debug, "hybrid_route": "unknown_image_fallback"},
            }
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


# ─────────────────────────── Debug artifact helpers ────────────────────────


def _save_region_debug(
    debug_dir: Optional[Path],
    basename: str,
    page_number: int,
    image: Image.Image,
    regions: List[Dict[str, Any]],
    label: str,
) -> None:
    """Save a page image with detected regions overlaid."""
    if debug_dir is None:
        return
    try:
        from pipeline.visualize import draw_regions
    except Exception as e:
        print(f"[debug] Could not import draw_regions: {e}")
        return

    debug_dir.mkdir(parents=True, exist_ok=True)
    out_path = debug_dir / f"{basename}_p{page_number:03d}_{label}.png"
    overlay = draw_regions(image, regions, score_threshold=0.0, show_index=True)
    overlay.save(out_path)
    print(f"[debug] Region overlay -> {out_path}")


def _write_page_outputs(
    page_doc: Dict[str, Any],
    page_dir: Path,
    basename: str,
    page_number: int,
) -> Dict[str, str]:
    """Write per-page HTML/JSON/Markdown immediately after a page finishes."""
    page_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{basename}_p{page_number:03d}"
    html_path = page_dir / f"{stem}.html"
    json_path = page_dir / f"{stem}.json"
    md_path = page_dir / f"{stem}.md"

    html_path.write_text(build_html(page_doc, title=stem), encoding="utf-8")
    write_json(page_doc, str(json_path))
    write_markdown(page_doc, str(md_path), title=stem)

    print(
        f"[page {page_number}] Page outputs -> {page_dir / stem}.{ '{html,json,md}' }"
    )
    return {"html": str(html_path), "json": str(json_path), "md": str(md_path)}


def _make_error_page(
    page_number: int, image_size: tuple, error: Exception
) -> Dict[str, Any]:
    """Create a synthetic page when one page fails, so multipage runs continue."""
    return build_page(
        page_number,
        image_size,
        [
            {
                "region_id": make_region_id(page_number, 0),
                "detector_type": "Error",
                "type": "Text",
                "bbox": [0, 0, image_size[0], min(image_size[1], 120)],
                "score": 0.0,
                "content": {
                    "text": f"[ERROR processing page {page_number}: {type(error).__name__}: {error}]",
                    "script": "unknown",
                    "engine": "system",
                    "n_lines": 1,
                },
                "used_fallback": True,
            }
        ],
    )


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
    debug_dir: Optional[Path] = None,
    basename: str = "document",
    image_out_dir: Optional[Path] = None,
    n_pages: int = 1,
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

    _save_region_debug(debug_dir, basename, page_number, page_image, regions, "regions")

    # Per-image output folder: save the input page and the preprocessed
    # (deskewed + ghost-clean) page, so each image's full story lives in one
    # folder alongside the region overlay and the final outputs.
    if image_out_dir is not None:
        try:
            image_out_dir.mkdir(parents=True, exist_ok=True)
            tag = "" if n_pages == 1 else f"_p{page_number:03d}"
            image.convert("RGB").save(image_out_dir / f"{basename}{tag}_input.png")
            det_image.convert("RGB").save(
                image_out_dir / f"{basename}{tag}_preprocessed.png"
            )
        except Exception as e:
            print(f"[page {page_number}] could not save folder images: {e}")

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
    save_region_debug: bool = True,
    save_page_outputs: bool = True,
    continue_on_page_error: bool = True,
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

    # In hybrid mode the raw whitespace regions are already the structural
    # unit we want. Consolidation can merge good blocks into worse OCR units.
    try:
        ade = ADEAgent(
            debug=debug,
            backend=ade_backend,
            consolidate=True,
        )
    except TypeError:
        # Backward-compatible if the local ADEAgent has no consolidate arg.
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
            max_new_tokens=1024 if use_hybrid else 3072,
        )

    # Classical OCR/Pix2Tex is disabled in hybrid by default because mixed
    # Bangla-English handwriting and Pix2Tex hallucinations were damaging
    # output quality. Hybrid uses Qwen as the recognizer and preserves bad
    # regions as images instead of forcing Pix2Tex.
    if not use_vlm and not use_hybrid:
        ocr = OCREngine(
            use_cuda=use_cuda,
            enable_bangla=enable_bangla,
            enable_pix2tex=enable_pix2tex,
        )

    # One folder per input image holds everything for that image:
    #   <basename>_input.png, <basename>_preprocessed.png,
    #   <basename>_regions.png (overlay), and <basename>.{html,json,md}.
    img_folder = out_dir / basename
    img_folder.mkdir(parents=True, exist_ok=True)
    debug_dir = img_folder if save_region_debug else None
    image_out_dir = img_folder
    page_dir = None  # per-page duplication folder is superseded by img_folder

    page_dicts: List[Dict[str, Any]] = []
    page_outputs: Dict[str, Dict[str, str]] = {}
    for idx, page_img in enumerate(pages):
        page_number = idx + 1
        try:
            page_dict = process_page(
                idx,
                page_img,
                ade,
                ocr,
                qwen,
                use_vlm=use_vlm,
                use_hybrid=use_hybrid,
                debug=debug,
                debug_dir=debug_dir,
                basename=basename,
                image_out_dir=image_out_dir,
                n_pages=len(pages),
            )
        except Exception as e:
            print(f"[page {page_number}] ERROR: {type(e).__name__}: {e}")
            if not continue_on_page_error:
                raise
            page_dict = _make_error_page(page_number, page_img.size, e)

        page_dicts.append(page_dict)

        if page_dir is not None:
            page_doc = build_document(
                source=f"{input_path.name}#page={page_number}", pages=[page_dict]
            )
            page_outputs[f"page_{page_number:03d}"] = _write_page_outputs(
                page_doc, page_dir, basename, page_number
            )

        # Keep partial combined outputs alive after each page so a later crash
        # does not lose earlier pages.
        partial_doc = build_document(source=str(input_path.name), pages=page_dicts)
        write_json(partial_doc, str(img_folder / f"{basename}.partial.json"))
        write_markdown(
            partial_doc, str(img_folder / f"{basename}.partial.md"), title=basename
        )

    document = build_document(source=str(input_path.name), pages=page_dicts)

    html_path = img_folder / f"{basename}.html"
    json_path = img_folder / f"{basename}.json"
    md_path = img_folder / f"{basename}.md"

    html_str = build_html(document, title=basename)
    html_path.write_text(html_str, encoding="utf-8")
    write_json(document, str(json_path))
    write_markdown(document, str(md_path), title=basename)

    print(f"\n[done] HTML -> {html_path}")
    print(f"[done] JSON -> {json_path}")
    print(f"[done] MD   -> {md_path}")
    result_paths = {"html": str(html_path), "json": str(json_path), "md": str(md_path)}
    result_paths["folder"] = str(img_folder)
    return result_paths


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
        "--no-region-debug",
        action="store_true",
        help="Do not save per-page region overlay images.",
    )
    p.add_argument(
        "--no-page-outputs",
        action="store_true",
        help="Do not write page_NN html/json/md files as each page completes.",
    )
    p.add_argument(
        "--stop-on-page-error",
        action="store_true",
        help="Abort multipage processing when one page fails instead of writing an error page.",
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
        save_region_debug=not args.no_region_debug,
        save_page_outputs=not args.no_page_outputs,
        continue_on_page_error=not args.stop_on_page_error,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
