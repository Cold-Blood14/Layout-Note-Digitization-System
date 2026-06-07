"""
ocr_qwen.py
Vision-Language Model OCR engine with multiple backend choices.

Day-1 fixes vs previous version:
    - max_pixels limit on the processor caps the number of vision tokens
      generated per image. The primary OOM cause was large photographed
      pages producing thousands of patches and quadratic attention cost.
    - Empty CUDA cache between regions to limit fragmentation.
    - PYTORCH_CUDA_ALLOC_CONF set early to enable expandable segments.
    - Figure-marker handling in output parsing: detects [FIGURE], [FIG],
      [FIG.], [FIGURES], typo variants — splits them out as part type
      'figure' so the renderer can insert a placeholder or (with masking
      architecture) the actual crop.

Supported backends:
    - qwen2.5-vl-3b   safe baseline (default).
    - qwen3-vl-4b     better quality at bf16, fits in 12 GB.
    - qwen3-vl-8b     best quality; requires 4-bit via bitsandbytes.

Public API:
    QwenOCREngine.extract_region(region_pil)
        -> {"parts": [{"type": ..., "content": ...}, ...],
            "raw":   str}
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import os
import gc
import re
import logging

# Must be set BEFORE torch first imports CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image

from pipeline.vlm_preprocess import vlm_preprocess

logger = logging.getLogger(__name__)

MODEL_RECIPES: Dict[str, Dict[str, Any]] = {
    "qwen3-vl-8b": {
        "hf_id": "Qwen/Qwen3-VL-8B-Instruct",
        "loader": "auto_image_text",
        "quantize": True,
    },
}
DEFAULT_MODEL = "qwen3-vl-8b"

# Vision-token budget. Qwen uses 28×28 patches; max_pixels is in original
# pixel count and the processor downsizes if exceeded.
#   1280 * 28 * 28 ≈ 1 M patch-equivalent — fine for full-page notes.
#   Drop to 1024 * 28 * 28 if still OOM on the 8B model.
DEFAULT_MAX_PIXELS = 1280 * 28 * 28
DEFAULT_MIN_PIXELS = 256 * 28 * 28

TEXT_REGION_PROMPT = (
    "You are transcribing one cropped region from handwritten academic notes. "
    "The region may contain English, Bangla, or mixed English-Bangla text.\n\n"
    "Transcribe exactly what is written.\n"
    "- Preserve original script: Bangla as Bangla Unicode, English as Latin text.\n"
    "- Preserve line breaks, bullets, arrows, numbering, and symbols.\n"
    "- Do not translate, summarize, explain, or correct spelling.\n"
    "- If a word is unclear, write [illegible].\n"
    "Output only the transcription."
)

TABLE_REGION_PROMPT = (
    "This is a cropped table-like region from handwritten academic notes.\n"
    "Transcribe it as a GitHub-style Markdown table if possible.\n"
    "Preserve Bangla and English exactly in their original scripts.\n"
    "Do not explain. Output only the table or transcription."
)

MIXED_REGION_PROMPT = (
    "This is a cropped mixed region from handwritten academic notes. "
    "It may contain text, formulas, arrows, labels, or small diagrams.\n\n"
    "Transcribe all readable text exactly. Preserve line breaks and symbols. "
    "Write equations in LaTeX only when they are clearly mathematical. "
    "If part of the region is a drawing, do not invent text for it.\n"
    "Output only the transcription."
)

FORMULA_REGION_PROMPT = (
    "This is a cropped formula or math-like region from handwritten notes.\n"
    "Transcribe readable surrounding text exactly. "
    "Write clear equations in LaTeX. "
    "Do not invent missing symbols. Use [illegible] for unclear parts.\n"
    "Output only the transcription."
)

EXTRACTION_PROMPT = (
    "You are an OCR transcription tool for a photograph of handwritten "
    "academic notes from Bangladesh. The text may be English, Bangla "
    "(বাংলা), or BOTH intermixed within a single line — code-switching "
    "is normal and expected in this content.\n\n"
    "Rules:\n"
    "1. Transcribe EXACTLY what is written, in the original script.\n"
    "   - English handwriting -> Latin characters.\n"
    "   - Bangla handwriting  -> Bangla Unicode (বাংলা).\n"
    "   - Do NOT transliterate either direction: never romanize Bangla, "
    "never convert English into Bangla.\n"
    "2. Preserve the original word order across language switches. If a "
    "line reads Bangla-then-English, output it Bangla-then-English.\n"
    "3. Mathematical content: put display equations on their own line, "
    "wrapped in a double-dollar delimiter (two dollar signs on each "
    "side, LaTeX style). Put inline math in a single-dollar delimiter "
    "(one dollar sign on each side). Never transcribe math phonetically.\n"
    "4. If the region is a table, output a GitHub-style markdown table "
    "using pipe (|) separators, one row per line.\n"
    "5. If a portion is unreadable, write [illegible]. NEVER invent, "
    "guess, or repeat text to fill space.\n"
    "6. If the region is a diagram or figure with no readable text, "
    "output exactly: [FIGURE]\n"
    "7. If the region is empty, output exactly: [EMPTY]\n"
    "8. Output ONLY the transcription. No commentary, no labels, no "
    "explanations."
)

_DISPLAY_FORMULA = re.compile(r"\$\$\s*(.+?)\s*\$\$", re.DOTALL)
# Catches [FIGURE], [FIGURES], [FIGUR], [FIGUE], [FIG], [FIG.] etc.
_FIGURE_MARKER = re.compile(r"\[FIG[A-Z]*\.?\]", re.IGNORECASE)


def _pad_to_safe_aspect(
    img: Image.Image, max_ratio: float = 180.0, fill: int = 255
) -> Image.Image:

    img = img.convert("RGB")
    w, h = img.size
    if w == 0 or h == 0:
        return img
    long_side, short_side = max(w, h), min(w, h)
    if long_side / short_side <= max_ratio:
        return img
    needed_short = int(round(long_side / max_ratio)) + 1
    if w >= h:  # too wide -> pad height
        canvas = Image.new("RGB", (w, needed_short), (fill, fill, fill))
        canvas.paste(img, (0, (needed_short - h) // 2))
    else:  # too tall -> pad width
        canvas = Image.new("RGB", (needed_short, h), (fill, fill, fill))
        canvas.paste(img, ((needed_short - w) // 2, 0))
    return canvas


class QwenOCREngine:
    def __init__(
        self,
        model_key: str = DEFAULT_MODEL,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 1024,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 4,
        do_preprocess: bool = True,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        min_pixels: int = DEFAULT_MIN_PIXELS,
    ):
        if model_key not in MODEL_RECIPES:
            raise ValueError(
                f"Unknown model_key {model_key!r}. "
                f"Choose one of: {list(MODEL_RECIPES.keys())}"
            )
        self.recipe = MODEL_RECIPES[model_key]
        self.model_key = model_key
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.do_preprocess = do_preprocess
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self._model = None
        self._processor = None

    # ─────────────────────────────── Loading ─────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        hf_id = self.recipe["hf_id"]
        loader = self.recipe["loader"]
        quantize = self.recipe["quantize"]

        print(
            f"[qwen] Loading {hf_id} (loader={loader}, "
            f"quantize={quantize}, max_pixels={self.max_pixels}) ..."
        )

        kwargs: Dict[str, Any] = {"device_map": self.device}

        if quantize:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as e:
                raise ImportError(
                    "4-bit quantization needs bitsandbytes:\n"
                    "    pip install bitsandbytes accelerate"
                ) from e
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = self.dtype

        processor_kwargs = dict(
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

        if loader == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                hf_id, **kwargs
            )
            self._processor = AutoProcessor.from_pretrained(hf_id, **processor_kwargs)

        elif loader == "auto_image_text":
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self._model = AutoModelForImageTextToText.from_pretrained(hf_id, **kwargs)
            self._processor = AutoProcessor.from_pretrained(hf_id, **processor_kwargs)
        else:
            raise ValueError(f"Unknown loader: {loader}")

        self._model.eval()
        print(f"[qwen] Model ready: {hf_id}")

    # ─────────────────────────────── Inference ──────────────────────────

    def extract_region(
        self,
        region_img: Image.Image,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._ensure_loaded()

        if self.do_preprocess:
            input_img = vlm_preprocess(region_img)
        else:
            input_img = region_img.convert("RGB")

        # Guard against extreme-aspect crops that Qwen's smart_resize rejects.
        input_img = _pad_to_safe_aspect(input_img)

        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as e:
            raise ImportError("Missing dependency: pip install qwen-vl-utils") from e

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": input_img},
                    {"type": "text", "text": prompt or EXTRACTION_PROMPT},
                ],
            }
        ]

        chat_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        try:
            with torch.no_grad():
                gen_kwargs = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": False,
                    "pad_token_id": self._processor.tokenizer.eos_token_id,
                }
                if self.repetition_penalty and self.repetition_penalty != 1.0:
                    gen_kwargs["repetition_penalty"] = self.repetition_penalty
                if self.no_repeat_ngram_size and self.no_repeat_ngram_size > 0:
                    gen_kwargs["no_repeat_ngram_size"] = self.no_repeat_ngram_size
                generated = self._model.generate(**inputs, **gen_kwargs)
        except torch.cuda.OutOfMemoryError as oom:
            torch.cuda.empty_cache()
            logger.warning(f"[qwen] OOM on region — skipping. {oom}")
            return {"parts": [{"type": "error", "content": "[OOM]"}], "raw": "[OOM]"}

        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated)]
        raw_output = self._processor.batch_decode(trimmed, skip_special_tokens=True)[
            0
        ].strip()

        # Free per-region tensors before next region.
        del inputs, generated, trimmed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "parts": self._parse_output(raw_output),
            "raw": raw_output,
        }

    # ─────────────────────────────── Output parsing ─────────────────────

    @staticmethod
    def _parse_output(text: str) -> List[Dict[str, str]]:
        stripped = text.strip()
        if stripped == "[EMPTY]":
            return [{"type": "empty", "content": ""}]
        if stripped == "[FIGURE]":
            return [{"type": "figure", "content": ""}]

        # Build interleaved parts: text / display-formula / figure-marker
        parts: List[Dict[str, str]] = []
        cursor = 0

        # First pass: locate every span we want to split out.
        spans = []
        for m in _DISPLAY_FORMULA.finditer(text):
            spans.append((m.start(), m.end(), "formula", m.group(1).strip()))
        for m in _FIGURE_MARKER.finditer(text):
            spans.append((m.start(), m.end(), "figure", ""))
        spans.sort(key=lambda s: s[0])

        for s_start, s_end, s_type, s_payload in spans:
            before = text[cursor:s_start].strip()
            if before:
                parts.append({"type": "text", "content": before})
            parts.append({"type": s_type, "content": s_payload})
            cursor = s_end

        trailing = text[cursor:].strip()
        if trailing:
            parts.append({"type": "text", "content": trailing})

        if not parts:
            parts = [{"type": "text", "content": stripped}]
        return parts
