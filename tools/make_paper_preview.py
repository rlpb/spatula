"""Draw docs/paper-pages.png: the six pages of the paper, side by side.

The pages are rendered from paper/SPATULA_paper.pdf on a transparent
background, so the image sits on GitHub's light and dark themes alike::

    python tools/make_paper_preview.py

Requires pymupdf and Pillow.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FONTS = ROOT / "app" / "assets" / "fonts"
PAPER = ROOT / "paper" / "SPATULA_paper.pdf"

SCALE = 2


def font(weight: str, size: float) -> ImageFont.FreeTypeFont:
    path = FONTS / f"Poppins-{weight}.ttf"
    if not path.is_file():  # never fall back to a font installed on this machine
        raise FileNotFoundError(path)
    return ImageFont.truetype(str(path), int(size * SCALE))


def s(v: float) -> int:
    return int(round(v * SCALE))


def render_page(doc: pymupdf.Document, index: int, width_px: int) -> Image.Image:
    page = doc[index]
    zoom = width_px / page.rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=255)
    return mask


def place(canvas: Image.Image, img: Image.Image, xy: tuple[int, int], radius: int, shadow: int) -> None:
    """Paste with rounded corners over a soft drop shadow."""
    mask = rounded_mask(img.size, radius)
    pad = s(40)
    blur = Image.new("L", (img.width + 2 * pad, img.height + 2 * pad), 0)
    blur.paste(mask.point(lambda v: v * shadow // 255), (pad, pad + s(10)))
    blur = blur.filter(ImageFilter.GaussianBlur(s(16)))
    canvas.paste((0, 0, 0), (xy[0] - pad, xy[1] - pad), blur)
    canvas.paste(img, xy, mask)


def paper_pages(doc: pymupdf.Document) -> Image.Image:
    page_w, gap, pad = 250, 22, 34
    pages = [render_page(doc, i, s(page_w)) for i in range(doc.page_count)]
    page_h = pages[0].height / SCALE
    W = pad * 2 + len(pages) * page_w + (len(pages) - 1) * gap
    H = pad * 2 + page_h
    canvas = Image.new("RGBA", (s(W), s(H)), (0, 0, 0, 0))
    for i, img in enumerate(pages):
        xy = (s(pad + i * (page_w + gap)), s(pad))
        mask = rounded_mask(img.size, s(4))
        shadow = Image.new("L", canvas.size, 0)
        shadow.paste(mask.point(lambda v: v * 90 // 255), (xy[0], xy[1] + s(6)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(s(10)))
        layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        layer.putalpha(shadow)
        canvas = Image.alpha_composite(canvas, layer)
        canvas.paste(img, xy, mask)
    return canvas


def main() -> None:
    doc = pymupdf.open(PAPER)
    path = DOCS / "paper-pages.png"
    paper_pages(doc).save(path, optimize=True)
    print(f"docs/paper-pages.png: {Image.open(path).size}, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
