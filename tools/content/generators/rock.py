"""An example builder: a rock from a seed.

    python rock.py ITEM.json OUT_DIR

Reads the item the harness wrote (id, seed, params: size in metres, detail 1-5, tint, roughness, texture)
and writes OUT_DIR/<id>.glb: a subdivided icosahedron cut by random planes, with its base at height 0 and
its pivot under its centre, smooth normals, texture coordinates projected along each face's main axis,
tangents, and three embedded textures made from noise (base colour, normal, occlusion/roughness/metalness).
The same item gives the same bytes on every machine. It shows the contract a builder keeps, not how to
make a good rock: real ones come from scans or sculpts through a script of the same shape.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from content import gltf, images, noise  # noqa: E402

def normalize(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / length, v[1] / length, v[2] / length)


def icosphere(detail: int):
    t = (1 + 5 ** 0.5) / 2
    points = [normalize(p) for p in ((-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                                     (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(detail):
        middle, split = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in middle:
                points.append(normalize(tuple((points[a][i] + points[b][i]) / 2 for i in range(3))))
                middle[key] = len(points) - 1
            return middle[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = split
    return points, faces


def shape(points, rng: random.Random, size: float):
    """Cuts the sphere by random planes, squashes it, sets it on the ground and scales it to `size`."""
    for _ in range(18):
        normal = normalize((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
        offset, depth = rng.uniform(0.55, 0.95), rng.uniform(0.3, 0.9)
        cut = []
        for p in points:
            over = p[0] * normal[0] + p[1] * normal[1] + p[2] * normal[2] - offset
            cut.append(tuple(p[i] - normal[i] * over * depth for i in range(3)) if over > 0 else p)
        points = cut
    squash = (rng.uniform(0.75, 1.0), rng.uniform(0.5, 0.85), rng.uniform(0.75, 1.0))
    points = [(p[0] * squash[0], max(p[1] * squash[1], -0.32), p[2] * squash[2]) for p in points]
    low = [min(p[i] for p in points) for i in range(3)]
    high = [max(p[i] for p in points) for i in range(3)]
    scale = size / max(high[i] - low[i] for i in range(3))
    centre = ((low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2)
    return [tuple((p[i] - centre[i]) * scale for i in range(3)) for p in points]


def main(argv: list[str]) -> int:
    item = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = Path(argv[1])
    params = item.get("params", {})
    rng = random.Random(int(item["seed"]))
    size = float(params.get("size", 0.5))
    detail = max(1, min(5, int(params.get("detail", 2))))
    tint_name = params.get("tint", "grey")
    points, faces = icosphere(detail)
    points = shape(points, rng, size)

    smooth = [[0.0, 0.0, 0.0] for _ in points]
    for a, b, c in faces:
        u = tuple(points[b][i] - points[a][i] for i in range(3))
        v = tuple(points[c][i] - points[a][i] for i in range(3))
        cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        for index in (a, b, c):
            for i in range(3):
                smooth[index][i] += cross[i]
    smooth = [normalize(n) for n in smooth]

    positions, normals, coordinates, tangents, indices = [], [], [], [], []
    density = 1.0 / max(size, 1e-6)  # the texture covers the rock once along its largest side
    for a, b, c in faces:
        u = tuple(points[b][i] - points[a][i] for i in range(3))
        v = tuple(points[c][i] - points[a][i] for i in range(3))
        face = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if face[0] * face[0] + face[1] * face[1] + face[2] * face[2] < 1e-18:
            continue  # a triangle the flat base collapsed
        axis = max(range(3), key=lambda i: abs(face[i]))
        along, up = ((2, 1), (0, 2), (0, 1))[axis]  # the two axes the texture runs along
        for index in (a, b, c):
            p, n = points[index], smooth[index]
            positions += p
            normals += n
            coordinates += (p[along] * density, p[up] * density)
            t = [0.0, 0.0, 0.0]
            t[along] = 1.0
            dot = t[0] * n[0] + t[1] * n[1] + t[2] * n[2]
            t = normalize(tuple(t[i] - n[i] * dot for i in range(3)))
            bitangent = [0.0, 0.0, 0.0]
            bitangent[up] = 1.0
            cross = (n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0])
            handed = 1.0 if cross[0] * bitangent[0] + cross[1] * bitangent[1] + cross[2] * bitangent[2] >= 0 else -1.0
            tangents += (*t, handed)
            indices.append(len(indices))

    side = int(params.get("texture", 64))
    colour, normal, orm = noise.surface(rng, side, noise.TINTS.get(tint_name, noise.TINTS["grey"]),
                                        float(params.get("roughness", 0.8)))
    name = item["id"]
    builder = gltf.Builder("airender content example: rock")
    primitive = {"attributes": {"POSITION": builder.accessor(positions, "VEC3"),
                                "NORMAL": builder.accessor(normals, "VEC3"),
                                "TEXCOORD_0": builder.accessor(coordinates, "VEC2"),
                                "TANGENT": builder.accessor(tangents, "VEC4")},
                 "indices": builder.accessor(indices, "SCALAR", 5125, 34963), "material": 0, "mode": 4}
    builder.doc.update({
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [primitive]}],
        "materials": [{
            "name": f"rock_{tint_name}",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": builder.image(f"{name}_basecolor", images.png_bytes(side, side, colour))},
                "metallicRoughnessTexture": {"index": builder.image(f"{name}_orm", images.png_bytes(side, side, orm))},
                "metallicFactor": 1.0, "roughnessFactor": 1.0},
            "normalTexture": {"index": builder.image(f"{name}_normal", images.png_bytes(side, side, normal))},
        }],
    })
    builder.write(out / f"{name}.glb")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
