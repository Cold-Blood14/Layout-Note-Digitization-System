"""
output_markdown.py
Assembles per-page regions into a single Markdown file plus external
figure images.

Why Markdown in addition to HTML:
    The HTML output embeds every figure as a base64 data URI, which makes
    it self-contained but unusable as a RAG corpus (multi-megabyte data
    URIs wreck chunkers and embedding pipelines). This module writes clean
    Markdown with figures as EXTERNAL PNG files referenced by relative
    path, so the .md stays small, readable, and ready to feed into a RAG
    ingestion pipeline.

Operates purely on the document dict produced by
output_json.build_document, so it is decoupled from the rest of the
pipeline (same input as build_html and write_json).

Layout written by write_markdown(document, out_path):
    out_path                        e.g. outputs/notes.md
    <out_path stem>_figures/        e.g. outputs/notes_figures/
        figure_001.png
        figure_002.png

Public API:
    build_markdown(document, figures_dir="figures", title=None)
        -> (markdown_text, {relative_path: image_bytes})
    write_markdown(document, out_path, title=None)
        -> path to the written .md file
"""

from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import base64
import re

# The literal double-dollar LaTeX delimiter, assembled at runtime so the
# source file never contains two adjacent dollar signs. Generated output is
# written with normal file IO and is unaffected; this only keeps the source
# robust against tooling that mangles a literal pair of dollar signs.
_DD = "$" + "$"


def _decode_data_uri(uri: str) -> Tuple[Optional[bytes], Optional[str]]:
    """Decode a 'data:image/<fmt>;base64,...' URI into (bytes, ext).

    Returns (None, None) if `uri` is not a data URI (e.g. already a path).
    """
    if not isinstance(uri, str) or not uri.startswith("data:"):
        return None, None
    try:
        header, b64 = uri.split(",", 1)
    except ValueError:
        return None, None
    m = re.search(r"image/(\w+)", header)
    fmt = m.group(1).lower() if m else "png"
    if fmt == "jpeg":
        fmt = "jpg"
    try:
        data = base64.b64decode(b64)
    except Exception:
        return None, None
    return data, fmt


def _alt_escape(s: str) -> str:
    """Sanitize text for use inside a Markdown image alt/caption."""
    return (s or "").replace("[", "(").replace("]", ")").replace("\n", " ").strip()


def _emit_image(payload: Dict[str, Any],
                figures_dir: str,
                counter: List[int],
                images: Dict[str, bytes]) -> str:
    """Decode an image payload to an external file; return a Markdown ref."""
    uri = payload.get("image", "")
    caption = _alt_escape(payload.get("caption", "Figure")) or "Figure"
    data, fmt = _decode_data_uri(uri)
    if data is None:
        # Not a data URI — assume it is already a usable path/reference.
        return f"![{caption}]({uri})"
    counter[0] += 1
    fname = f"figure_{counter[0]:03d}.{fmt}"
    rel = f"{figures_dir}/{fname}"
    images[rel] = data
    return f"![{caption}]({rel})"


def _render_region_md(region: Dict[str, Any],
                      figures_dir: str,
                      counter: List[int],
                      images: Dict[str, bytes]) -> str:
    """Render one region dict to a Markdown block (or '' to skip)."""
    rtype = region.get("type", "Text")
    payload = region.get("content", {}) or {}
    is_figure = region.get("is_figure", False)

    # Pre-extracted figures / tables / image fallbacks -> external image.
    if (is_figure or rtype in ("Figure", "Table", "Image")) and "image" in payload:
        return _emit_image(payload, figures_dir, counter, images)

    # Mixed: a diagram/flowchart-with-text region. Emit the diagram crop
    # (if attached) as an external image first, then the transcribed labels,
    # so the figure is preserved AND its text stays searchable for RAG.
    if rtype == "Mixed" and "parts" in payload:
        chunks: List[str] = []
        if payload.get("image"):
            chunks.append(_emit_image(payload, figures_dir, counter, images))
        for part in payload["parts"]:
            ptype = part.get("type")
            content = (part.get("content") or "").strip()
            if not content:
                continue
            if ptype == "text":
                chunks.append(content)
            elif ptype == "formula":
                chunks.append(f"{_DD}\n{content}\n{_DD}")
        return "\n\n".join(chunks)

    # Text-bearing regions.
    if rtype in ("Text", "Title", "List") and "text" in payload:
        text = (payload.get("text") or "").strip()
        if not text:
            return ""
        if rtype == "Title":
            return "## " + " ".join(text.splitlines())
        if rtype == "List":
            out: List[str] = []
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                out.append(ln if ln.startswith(("-", "*", "\u2022")) else f"- {ln}")
            return "\n".join(out)
        return text

    # Standalone LaTeX formula.
    if "latex" in payload:
        latex = (payload.get("latex") or "").strip()
        return f"{_DD}\n{latex}\n{_DD}" if latex else ""

    # Bare image payload without an explicit figure type.
    if "image" in payload:
        return _emit_image(payload, figures_dir, counter, images)

    return ""


def _frontmatter(document: Dict[str, Any], title: Optional[str]) -> str:
    src = document.get("source", "")
    t = title or src or "Digitized Note"
    fields = [
        "---",
        f"title: {t}",
        f"source: {src}",
        f"system: {document.get('system', '')}",
        f"schema_version: {document.get('schema_version', '')}",
        f"generated_at: {document.get('generated_at', '')}",
        f"pages: {len(document.get('pages', []))}",
        "---",
    ]
    return "\n".join(fields)


def build_markdown(document: Dict[str, Any],
                   figures_dir: str = "figures",
                   title: Optional[str] = None
                   ) -> Tuple[str, Dict[str, bytes]]:
    """Build the Markdown text and the set of figure files to write.

    Returns:
        markdown_text: the full .md contents (UTF-8).
        images:        {relative_path: png_bytes} for each extracted figure.
                       relative_path is relative to the .md file location.
    """
    counter = [0]
    images: Dict[str, bytes] = {}
    blocks: List[str] = [_frontmatter(document, title)]

    pages = document.get("pages", [])
    for page_idx, page in enumerate(pages):
        if page_idx > 0:
            blocks.append("---")  # thematic break between pages
        for region in page.get("regions", []):
            frag = _render_region_md(region, figures_dir, counter, images)
            if frag:
                blocks.append(frag)

    return "\n\n".join(blocks) + "\n", images


def write_markdown(document: Dict[str, Any],
                   out_path: str,
                   title: Optional[str] = None,
                   figures_dirname: Optional[str] = None) -> str:
    """Write output.md plus an external figures directory next to it.

    Args:
        out_path:        Destination .md path, e.g. 'outputs/notes.md'.
        figures_dirname: Name of the sibling figures directory. Defaults to
                         '<md stem>_figures' to avoid collisions when
                         several documents share an output directory.
    Returns:
        The path to the written .md file.
    """
    out_path = Path(out_path)
    if figures_dirname is None:
        figures_dirname = f"{out_path.stem}_figures"

    md_text, images = build_markdown(
        document, figures_dir=figures_dirname, title=title
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md_text, encoding="utf-8")

    if images:
        fig_dir = out_path.parent / figures_dirname
        fig_dir.mkdir(parents=True, exist_ok=True)
        for rel, data in images.items():
            (fig_dir / Path(rel).name).write_bytes(data)

    return str(out_path)
