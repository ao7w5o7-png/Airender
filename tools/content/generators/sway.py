"""An example builder: a looping sway clip from a seed.

    python sway.py ITEM.json OUT_DIR

Reads the item the harness wrote (id, seed, params: bones 2-32, duration in seconds, amplitude in degrees,
and the class's limits: fps) and writes OUT_DIR/<id>.glb: a chain of bones standing on the origin and one
animation named after the item in which each bone leans in the wind, further up the chain a little later.
Keys are at the class's rate; the motion is whole periods of sines, so the last pose is the first and the
root never leaves its place. It shows the contract a builder keeps: real clips come from capture or an
animator through a script of the same shape.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from content import gltf  # noqa: E402


def main(argv: list[str]) -> int:
    item = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = Path(argv[1])
    params, limits = item.get("params", {}), item.get("limits", {})
    name = item["id"]
    rng = random.Random(int(item["seed"]))
    bones = max(2, min(32, int(params.get("bones", 4))))
    fps = int(limits.get("fps", 30))
    frames = max(2, round(float(params.get("duration", 2.0)) * fps))
    amplitude = math.radians(float(params.get("amplitude", 6.0)))
    heading = rng.uniform(0.0, 2 * math.pi)  # the axis the chain leans about, in the ground plane
    axis = (math.cos(heading), 0.0, math.sin(heading))
    length = float(params.get("length", 2.0)) / bones

    builder = gltf.Builder("airender content example: sway")
    nodes = [{"name": "root", "children": [1]}]
    for index in range(1, bones):
        node = {"name": f"bone_{index:02d}", "translation": [0.0, length, 0.0]}
        if index + 1 < bones:
            node["children"] = [index + 1]
        nodes.append(node)
    times = builder.accessor([frame / fps for frame in range(frames + 1)], "SCALAR", 5126, None)
    samplers, channels = [], []
    for index in range(1, bones):
        lag = 0.35 * index + rng.uniform(-0.1, 0.1)
        share = amplitude * (0.6 + 0.4 * index / bones)
        keys = []
        for frame in range(frames + 1):
            phase = 2 * math.pi * (frame % frames) / frames  # the last key is the first: the loop closes
            half = 0.5 * share * (math.sin(phase - lag) + 0.3 * math.sin(2 * phase - 1.7 * lag))
            s = math.sin(half)
            keys += (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half))
        samplers.append({"input": times, "interpolation": "LINEAR",
                         "output": builder.accessor(keys, "VEC4", 5126, None)})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": index, "path": "rotation"}})
    builder.doc.update({"scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
                        "skins": [{"joints": list(range(bones)), "skeleton": 0}],
                        "animations": [{"name": name, "samplers": samplers, "channels": channels}]})
    out.mkdir(parents=True, exist_ok=True)
    builder.write(out / f"{name}.glb")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
