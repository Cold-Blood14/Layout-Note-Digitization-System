"""
ocr.py
Unified OCR engine that owns three models and routes between them:

    - TrOCR  (microsoft/trocr-large-handwritten)  : English handwriting, GPU
    - Tesseract (lang='ben+eng')                  : Bangla script detection + OCR
    - Pix2Tex                                     : Math formula -> LaTeX

Script detection strategy:
    For each line crop we run Tesseract with ben+eng first. If the result
    contains a meaningful proportion of Bangla codepoints (U+0980..U+09FF),
    we keep the Tesseract output. Otherwise we re-run with TrOCR for
    higher-quality English handwriting recognition.

Formula handling:
    Pix2Tex is attempted for regions classified as "Unclassified" (low
    layout confidence). On success we get LaTeX; on failure the caller
    falls back to embedding the crop as an image.

All three models are loaded lazily so a missing optional dep does not
break the whole pipeline.
"""

from __future__ import annotations
from typing import Optional, Dict, Any
import re
import logging
import warnings

import numpy as np
from PIL import Image
import torch
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

logger = logging.getLogger(__name__)

# Bangla Unicode block
_BANGLA_RANGE = re.compile(r"[\u0980-\u09FF]")


class OCREngine:
    def __init__(
        self,
        trocr_model_name: str = "microsoft/trocr-large-handwritten",
        use_cuda: bool = True,
        enable_pix2tex: bool = True,
        enable_bangla: bool = True,
        bangla_threshold: float = 0.30,
    ):
        """
        Args:
            trocr_model_name: Hugging Face model id for TrOCR.
            use_cuda: If True and CUDA is available, run TrOCR on GPU.
            enable_pix2tex: Load Pix2Tex for math regions.
            enable_bangla: Use Tesseract for Bangla detection/OCR.
            bangla_threshold: Min fraction of Bangla chars in a Tesseract
                              result for the line to be classified Bangla.
        """
        self.device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
        self.trocr_model_name = trocr_model_name
        self.bangla_threshold = bangla_threshold

        self._trocr_processor = None
        self._trocr_model = None

        self._pix2tex_model = None
        self.enable_pix2tex = enable_pix2tex

        self._tess_available = False
        self._bangla_available = False
        self.enable_bangla = enable_bangla

    # ─────────────────────────────── Lazy loaders ──────────────────────────

    def _ensure_trocr(self) -> None:
        if self._trocr_model is not None:
            return
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        print(f"[ocr] Loading TrOCR ({self.trocr_model_name}) on {self.device} ...")
        self._trocr_processor = TrOCRProcessor.from_pretrained(self.trocr_model_name)
        self._trocr_model = VisionEncoderDecoderModel.from_pretrained(
            self.trocr_model_name
        ).to(self.device)
        self._trocr_model.eval()
        print("[ocr] TrOCR ready.")

    def _ensure_tesseract(self) -> None:
        if self._tess_available:
            return
        try:
            import pytesseract
            import os

            # Optional override via env var — set this if tesseract isn't on PATH
            tess_cmd = os.environ.get("TESSERACT_CMD")
            if tess_cmd:
                pytesseract.pytesseract.tesseract_cmd = tess_cmd
            langs = pytesseract.get_languages(config="")
            self._tess_available = True
            self._bangla_available = "ben" in langs
            if not self._bangla_available:
                logger.warning(
                    "[ocr] Tesseract 'ben' language pack not installed; "
                    "Bangla OCR will be skipped."
                )
        except Exception as e:
            self._tess_available = False
            self._bangla_available = False
            logger.warning(f"[ocr] Tesseract not available: {e}")

    def _ensure_pix2tex(self) -> None:
        if self._pix2tex_model is not None or not self.enable_pix2tex:
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from pix2tex.cli import LatexOCR
            print("[ocr] Loading Pix2Tex ...")
            self._pix2tex_model = LatexOCR()
            print("[ocr] Pix2Tex ready.")
        except Exception as e:
            logger.warning(f"[ocr] Pix2Tex failed to load: {e}")
            self._pix2tex_model = None
            self.enable_pix2tex = False

    # ─────────────────────────────── Inference primitives ──────────────────

    def _run_trocr(self, image: Image.Image) -> str:
        self._ensure_trocr()
        pixel_values = self._trocr_processor(
            image.convert("RGB"), return_tensors="pt"
        ).pixel_values.to(self.device)
        with torch.no_grad():
            ids = self._trocr_model.generate(pixel_values, max_new_tokens=128)
        return self._trocr_processor.batch_decode(ids, skip_special_tokens=True)[
            0
        ].strip()

    def _run_tesseract(self, image: Image.Image, lang: str = "ben+eng") -> str:
        self._ensure_tesseract()
        if not self._tess_available:
            return ""
        try:
            import pytesseract

            return pytesseract.image_to_string(image, lang=lang).strip()
        except Exception as e:
            logger.debug(f"[ocr] Tesseract failure: {e}")
            return ""

    # ─────────────────────────────── Public routing API ────────────────────

    @staticmethod
    def _script_of(text: str, threshold: float) -> str:
        if not text:
            return "unknown"
        bangla_chars = len(_BANGLA_RANGE.findall(text))
        meaningful = len(re.sub(r"\s+", "", text))
        if meaningful == 0:
            return "unknown"
        return "bangla" if (bangla_chars / meaningful) >= threshold else "english"

    def ocr_line(self, line_img: Image.Image) -> Dict[str, Any]:
        """Recognize one line. Returns dict with text/script/engine.

        Routing:
            - If Bangla enabled: Tesseract(ben+eng) -> detect script.
                * Bangla -> keep Tesseract result.
                * English/unknown -> re-run with TrOCR for quality.
            - If Bangla disabled: TrOCR only.
        """
        if self.enable_bangla:
            self._ensure_tesseract()

        if self.enable_bangla and self._bangla_available:
            tess_text = self._run_tesseract(line_img, lang="ben+eng")
            script = self._script_of(tess_text, self.bangla_threshold)
            if script == "bangla":
                return {
                    "text": tess_text,
                    "script": "bangla",
                    "engine": "tesseract",
                }
            # English path: use TrOCR for better handwriting quality
            trocr_text = self._run_trocr(line_img)
            return {
                "text": trocr_text,
                "script": "english",
                "engine": "trocr",
            }

        # No Bangla available — pure TrOCR
        return {
            "text": self._run_trocr(line_img),
            "script": "english",
            "engine": "trocr",
        }

    def try_formula(
        self, region_img: Image.Image
    ) -> Optional[str]:  # latex Recognition

        if not self.enable_pix2tex:
            return None
        self._ensure_pix2tex()
        if self._pix2tex_model is None:
            return None
        try:
            latex = self._pix2tex_model(region_img.convert("RGB"))
            if latex and latex.strip():
                return latex.strip()
            return None
        except Exception as e:
            logger.debug(f"[ocr] Pix2Tex inference failure: {e}")
            return None
