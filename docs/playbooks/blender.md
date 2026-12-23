# Blender

- Blender (docs/architecture.md §8.25): a scene made in Blender is its glTF export with the add-on's extras
  (`tools/blender/airender`, installed by `python3 tools/air.py blender-install`), opened by path:
  `--scene X.glb` (aircli, aireditor; the editor loads it again whenever the file changes, which the add-on's
  Live Link does on every edit). Headless: `python3 tools/air.py blender-export X.blend X.glb`. No MCP server
  is involved: `air.py` runs Blender in the background (AIR_BLENDER, PATH, or the installer's registry entry).
