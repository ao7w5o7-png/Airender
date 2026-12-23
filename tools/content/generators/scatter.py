"""An example builder: a cell's scatter from a seed.

    python scatter.py ITEM.json OUT_DIR

Reads the item the harness wrote (id, seed, params: cell [x, z], size in metres, count, models, and the
class's limits: minSpacing, scale) and writes OUT_DIR/<id>.placement.json: instances placed by dart
throwing, no two closer than the class's spacing, each with a model, a yaw and a scale. A pure function of
its item: the same cell is the same on every machine, and the cell beside it never has to be loaded.
Heights are 0 here; a project's own builder asks its terrain.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    item = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    params, limits = item.get("params", {}), item.get("limits", {})
    rng = random.Random(int(item["seed"]))
    size = float(params.get("size", 64.0))
    models = list(params.get("models") or ["rock"])
    spacing = float(limits.get("minSpacing", 0.0))
    low, high = limits.get("scale", (1.0, 1.0))
    wanted = min(int(params.get("count", 100)), int(limits.get("maxInstances", 10 ** 9)))
    cell = max(spacing, 1e-6)
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    instances = []
    for _ in range(wanted * 30):
        if len(instances) >= wanted:
            break
        x, z = rng.uniform(0.0, size), rng.uniform(0.0, size)
        key = (int(x // cell), int(z // cell))
        if spacing > 0 and any((px - x) ** 2 + (pz - z) ** 2 < spacing * spacing
                               for dx in (-1, 0, 1) for dz in (-1, 0, 1)
                               for px, pz in grid.get((key[0] + dx, key[1] + dz), ())):
            continue
        grid.setdefault(key, []).append((x, z))
        instances.append({"model": models[rng.randrange(len(models))], "position": [round(x, 3), 0.0, round(z, 3)],
                          "yaw": round(rng.uniform(0.0, 360.0), 2), "scale": round(rng.uniform(low, high), 3)})
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    placement = {"cell": params.get("cell", [0, 0]), "size": size, "instances": instances}
    (out / f"{item['id']}.placement.json").write_bytes((json.dumps(placement, indent=1) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
