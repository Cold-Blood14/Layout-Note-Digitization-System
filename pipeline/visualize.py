"""
visualize.py
Visualization utilities — draw labeled bounding boxes on layout output.

Used by the debug script and any other component that needs to render
detected regions on an image for human inspection.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont


# Color per region type. Hand-tuned for visibility on both light and dark
# backgrounds. RGB tuples.
TYPE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Title":           (220,  60,  60),    # red
    "PlainText":       ( 50, 110, 230),    # blue
    "Text":            ( 50, 110, 230),    # blue (XY-cut output)
    "List":            ( 50, 180, 180),    # cyan
    "Figure":          (240, 130,  30),    # orange
    "FigureCaption":   (200, 110,  20),    # darker orange
    "Table":           (180,  60, 200),    # magenta
    "TableCaption":    (160,  80, 200),    # purple
    "TableFootnote":   (150,  90, 200),    # dark purple
    "IsolateFormula":  ( 50, 170,  60),    # green
    "FormulaCaption":  ( 80, 180,  80),    # light green
    "Abandon":         (140, 140, 140),    # gray
    "FullPage":        (100, 100, 100),    # dark gray
}
DEFAULT_COLOR = (100, 100, 100)


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    """Try common font paths; fall back to PIL default if none available."""
    for name in (
        "arial.ttf",                    # Windows
        "DejaVuSans.ttf",               # Linux
        "/Library/Fonts/Arial.ttf",     # macOS
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def draw_regions(image: Image.Image,
                 regions: List[Dict[str, Any]],
                 score_threshold: float = 0.0,
                 font_size: int = 14,
                 line_width: int = 3,
                 show_index: bool = True) -> Image.Image:
    """Return a copy of `image` with `regions` drawn as labeled boxes.

    Args:
        image:           PIL image to overlay on (any mode; converted to RGB).
        regions:         List of region dicts {"type", "bbox", "score"}.
        score_threshold: Skip regions below this score.
        font_size:       Label font size.
        line_width:      Box outline thickness.
        show_index:      Prefix labels with their index (#00, #01, ...).
    """
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    for idx, region in enumerate(regions):
        score = region.get("score", 1.0)
        if score < score_threshold:
            continue

        rtype = region.get("type", "Unknown")
        x1, y1, x2, y2 = region["bbox"]
        color = TYPE_COLORS.get(rtype, DEFAULT_COLOR)

        # Box (drawn with multiple offsets to simulate thickness on
        # PIL versions where `width=` is unsupported)
        for off in range(line_width):
            draw.rectangle(
                [x1 - off, y1 - off, x2 + off, y2 + off],
                outline=color,
            )

        # Label
        prefix = f"#{idx:02d} " if show_index else ""
        label = f"{prefix}{rtype} {score:.2f}"
        # Measure label
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = draw.textsize(label, font=font)

        # Label background — slightly transparent feel via thick rectangle
        pad = 3
        bg = [x1, max(0, y1 - th - 2 * pad), x1 + tw + 2 * pad, y1]
        draw.rectangle(bg, fill=color)
        draw.text(
            (x1 + pad, max(0, y1 - th - pad)),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return img


def stack_horizontally(images: List[Image.Image],
                       labels: Optional[List[str]] = None,
                       padding: int = 8,
                       bg_color: Tuple[int, int, int] = (245, 245, 245),
                       label_height: int = 28) -> Image.Image:
    """Concatenate images side-by-side with optional captions.

    Resizes all images to the same height (= max of inputs) preserving
    aspect ratio. Useful for preprocessing-variant comparisons.
    """
    if not images:
        raise ValueError("No images to stack")

    target_h = max(im.height for im in images)
    resized: List[Image.Image] = []
    for im in images:
        if im.height != target_h:
            new_w = int(im.width * (target_h / im.height))
            resized.append(im.resize((new_w, target_h), Image.LANCZOS))
        else:
            resized.append(im.copy())

    label_area = label_height if labels else 0
    total_w = sum(im.width for im in resized) + padding * (len(resized) + 1)
    total_h = target_h + 2 * padding + label_area

    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    font = _load_font(13)
    draw = ImageDraw.Draw(canvas)

    x = padding
    for i, im in enumerate(resized):
        canvas.paste(im, (x, padding + label_area))
        if labels:
            label = labels[i] if i < len(labels) else ""
            draw.text((x + 6, padding + 6), label, fill=(40, 40, 40), font=font)
        x += im.width + padding

    return canvas
