"""An example builder: a tiling surface from a seed.

    python surface.py ITEM.json OUT_DIR

Reads the item the harness wrote (id, seed, params: size in pixels, a power of two; tint, a name or
[r, g, b] as stored; roughness 0-1; relief) and writes the texture set OUT_DIR/<id>_basecolor.png,
<id>_normal.png and <id>_orm.png, all of one size and tiling. With `material` true it also writes
<id>.material.json, a definition that names the three textures: the same script then serves a batch of
kind `material`. It shows the contract a builder keeps; real surfaces come from scans or a painting tool
through a script of the same shape.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from content import images, noise  # noqa: E402


def linear(stored: float) -> float:
    """sRGB as stored (0-255) to linear (0-1), by the standard's piecewise curve."""
    c = stored / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def main(argv: list[str]) -> int:
    item = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    params = item.get("params", {})
    name = item["id"]
    size = int(params.get("size", 128))
    tint = params.get("tint", "grey")
    tint = tuple(int(v) for v in tint) if isinstance(tint, list) else noise.TINTS.get(tint, noise.TINTS["grey"])
    roughness = float(params.get("roughness", 0.7))
    colour, normal, orm = noise.surface(random.Random(int(item["seed"])), size, tint, roughness,
                                        float(params.get("relief", 2.2)))
    for role, pixels in (("basecolor", colour), ("normal", normal), ("orm", orm)):
        images.write_png(out / f"{name}_{role}.png", size, size, pixels)
    if params.get("material"):
        definition = {"name": name, "metallic": 0.0, "roughness": round(roughness, 3),
                      "baseColor": [round(linear(v), 4) for v in tint],
                      "textures": {role: f"{name}_{role}.png" for role in ("basecolor", "normal", "orm")}}
        (out / f"{name}.material.json").write_bytes((json.dumps(definition, indent=1) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
