"""Text on images in a real font (Helvetica, else Arial or DejaVu Sans), never OpenCV's Hershey fonts.

    from labels import put_label
    img = put_label(img, "real", (8, 8))          # numpy BGR (OpenCV) or a PIL image; returns the same kind
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_FILES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
]
MONO_FONT_FILES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
]


@lru_cache(maxsize=None)
def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    for path in MONO_FONT_FILES if mono else FONT_FILES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def put_label(img, text: str, xy=(8, 8), size: int | None = None, mono: bool = False, color=(255, 255, 255), box=(0, 0, 0, 170)):
    """Draw text on a dark box at xy (top-left); size defaults to ~3.5% of the image height (16 px at least)."""
    is_array = isinstance(img, np.ndarray)
    pil = Image.fromarray(img[..., ::-1]) if is_array else img
    pil = pil.convert("RGBA")
    size = size or max(16, round(pil.height * 0.035))
    face = font(size, mono)
    overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    left, top, right, bottom = draw.textbbox(xy, text, font=face)
    pad = max(3, size // 4)
    draw.rectangle((left - pad, top - pad, right + pad, bottom + pad), fill=box)
    draw.text(xy, text, font=face, fill=(*color, 255))
    out = Image.alpha_composite(pil, overlay).convert("RGB")
    return np.asarray(out)[..., ::-1].copy() if is_array else out
