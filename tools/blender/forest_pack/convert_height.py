"""Converts the forest content pack's height map (a 32-bit float EXR, PIZ-compressed) into raw floats the renderer
reads without an EXR decoder (docs/architecture.md §8.42).

Run by `air.py fetch-scenes forest_pack` as `blender --background --factory-startup --python convert_height.py --
PACK_FOLDER`. Writes terrain/maps/height.r32 (little-endian float32, rows from the image's top row down, x fastest)
and terrain/maps/height.json (its width, height and range).
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

SOURCE = Path("terrain/maps/T_ForestAppTerrain_A1_HeightRaw.exr")


def main() -> None:
    folder = Path(sys.argv[sys.argv.index("--") + 1])
    source = folder / SOURCE
    image = bpy.data.images.load(str(source))
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    channels = image.channels
    pixels = np.empty(width * height * channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    # Blender's rows run from the bottom up: flip them to the file's order. A one-channel image comes as RGBA with
    # the value in R, G and B.
    values = pixels.reshape(height, width, channels)[::-1, :, 0].copy()
    values.astype("<f4").tofile(folder / "terrain/maps/height.r32")
    info = {"width": width, "height": height, "min": float(values.min()), "max": float(values.max()),
            "source": str(SOURCE).replace("\\", "/")}
    (folder / "terrain/maps/height.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"height map {width} x {height}, {info['min']:.3f} .. {info['max']:.3f}")


main()
