from __future__ import annotations
from pathlib import Path
from typing import List

from PIL import Image, ImageOps

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
SUPPORTED_PDF_EXTS = {".pdf"}


def load_input(path: str | Path, pdf_zoom: float = 2.0) -> List[Image.Image]:
    """Load any supported input file as a list of RGB PIL pages.

    For images, applies EXIF Orientation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = path.suffix.lower()

    if ext in SUPPORTED_IMAGE_EXTS:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)  # respect phone-camera rotation
        return [img.convert("RGB")]

    if ext in SUPPORTED_PDF_EXTS:
        return _load_pdf_pages(path, zoom=pdf_zoom)

    raise ValueError(
        f"Unsupported file extension: {ext}. "
        f"Supported: {SUPPORTED_IMAGE_EXTS | SUPPORTED_PDF_EXTS}"
    )


def _load_pdf_pages(pdf_path: Path, zoom: float) -> List[Image.Image]:
    """Render each PDF page to a PIL image."""
    try:
        import fitz
    except ImportError as e:
        raise ImportError("PyMuPDF (fitz) is required for PDF input. ") from e

    pages: List[Image.Image] = []
    doc = fitz.open(str(pdf_path))
    try:
        matrix = fitz.Matrix(zoom, zoom)
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(img)
    finally:
        doc.close()

    return pages
