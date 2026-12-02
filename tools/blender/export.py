"""Exports a .blend for Airender without Blender's window (docs/architecture.md §8.25):

    blender -b --factory-startup scene.blend --python tools/blender/export.py -- out.glb

`python3 tools/air.py blender-export scene.blend out.glb` finds Blender and runs this.
"""

import sys
from pathlib import Path

import addon_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
addon_utils.enable("airender", default_set=True)

import airender  # noqa: E402  (after the add-on is registered)

print(f"Airender: exported {airender.export_scene(sys.argv[sys.argv.index('--') + 1])}")
