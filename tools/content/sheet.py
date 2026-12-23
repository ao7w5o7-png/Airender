"""Review sheets: many items' pictures in one image, for the eye that judges what numbers cannot.

Apart from `images.py` on purpose: generators name that module among their sources, and a change to how
sheets are drawn must not make every batch stale.
"""

from __future__ import annotations

from pathlib import Path


def draw(cells: list[tuple[str, Path | None, bool]], out: Path, columns: int = 6, size: int = 256) -> Path:
    """One image of many: each cell a capture with its item's name under it, a red frame around those
    that failed their rules. For the eye that judges what numbers cannot. Needs Pillow."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as error:
        raise RuntimeError("review sheets need Pillow (`pip install pillow`)") from error
    label = 18
    rows = (len(cells) + columns - 1) // columns
    page = Image.new("RGB", (columns * size, max(1, rows) * (size + label)), (24, 24, 24))
    pen = ImageDraw.Draw(page)
    for index, (name, image_path, ok) in enumerate(cells):
        x, y = index % columns * size, index // columns * (size + label)
        if image_path and image_path.is_file():
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                if max(image.size) * 2 <= size:  # a small texture fills its cell, in whole pixels
                    factor = size // max(image.size)
                    image = image.resize((image.width * factor, image.height * factor), Image.NEAREST)
                image.thumbnail((size, size))
                page.paste(image, (x + (size - image.width) // 2, y + (size - image.height) // 2))
        else:
            pen.text((x + 8, y + size // 2), "no capture", fill=(160, 160, 160))
        if not ok:
            pen.rectangle((x, y, x + size - 1, y + size - 1), outline=(220, 40, 40), width=3)
        pen.text((x + 4, y + size + 3), name[:size // 7], fill=(230, 230, 230))
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out)
    return out
