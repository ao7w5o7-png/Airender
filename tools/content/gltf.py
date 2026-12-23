"""glTF 2.0 as the validators and the builders need it: read a file and its buffers, measure what the
rules are about, write a binary file. No dependencies."""

from __future__ import annotations

import base64
import json
import math
import struct
from pathlib import Path

COMPONENTS = {5120: ("b", 1, 127.0), 5121: ("B", 1, 255.0), 5122: ("h", 2, 32767.0), 5123: ("H", 2, 65535.0),
              5125: ("I", 4, 1.0), 5126: ("f", 4, 1.0)}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # column major
SAMPLED_TRIANGLES = 20000


class GltfError(Exception):
    pass


class Gltf:
    def __init__(self, doc: dict, buffers: list[bytes]):
        self.doc = doc
        self.buffers = buffers

    def read(self, index: int, limit: int | None = None) -> tuple[tuple, int]:
        """An accessor's values, flat, and how many make an element."""
        try:
            accessor = self.doc["accessors"][index]
            view = self.doc["bufferViews"][accessor["bufferView"]]
            code, size, scale = COMPONENTS[accessor["componentType"]]
            width = WIDTHS[accessor["type"]]
            data = self.buffers[view["buffer"]]
        except (KeyError, IndexError, TypeError) as error:
            raise GltfError(f"accessor {index} is not readable ({error})") from error
        count = accessor["count"] if limit is None else min(limit, accessor["count"])
        base = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride") or size * width
        try:
            if stride == size * width:
                flat = struct.unpack_from(f"<{count * width}{code}", data, base)
            else:
                flat = tuple(value for n in range(count)
                             for value in struct.unpack_from(f"<{width}{code}", data, base + n * stride))
        except struct.error as error:
            raise GltfError(f"accessor {index} reads past its buffer") from error
        if accessor.get("normalized") and scale != 1.0:
            flat = tuple(max(value / scale, -1.0) for value in flat)
        return flat, width


def load(path: Path) -> Gltf:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise GltfError(f"cannot read {path.name}: {error.strerror or error}") from error
    binary = b""
    try:
        if data[:4] == b"glTF":
            _, version, length = struct.unpack_from("<4sII", data, 0)
            if version != 2:
                raise GltfError(f"glTF version {version}, not 2")
            doc, offset = None, 12
            while offset + 8 <= min(length, len(data)):
                size, kind = struct.unpack_from("<II", data, offset)
                chunk = data[offset + 8:offset + 8 + size]
                if kind == 0x4E4F534A:
                    doc = json.loads(chunk.decode("utf-8"))
                elif kind == 0x004E4942:
                    binary = chunk
                offset += 8 + size + (-size % 4)
            if doc is None:
                raise GltfError("no JSON chunk")
        else:
            doc = json.loads(data.decode("utf-8"))
    except (ValueError, struct.error) as error:
        raise GltfError(f"not a glTF file ({error})") from error
    if not isinstance(doc, dict) or doc.get("asset", {}).get("version", "").split(".")[0] != "2":
        raise GltfError("not a glTF 2.0 document")
    buffers = []
    for entry in doc.get("buffers", []):
        uri = entry.get("uri")
        if uri is None:
            buffers.append(binary)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            try:
                buffers.append((path.parent / uri).read_bytes())
            except OSError as error:
                raise GltfError(f"buffer {uri} is missing") from error
    return Gltf(doc, buffers)


# --------------------------------------------------------------------------------------- transforms
def multiply(a: tuple, b: tuple) -> tuple:
    return tuple(sum(a[k * 4 + row] * b[column * 4 + k] for k in range(4)) for column in range(4) for row in range(4))


def node_matrix(node: dict) -> tuple:
    if "matrix" in node:
        return tuple(float(v) for v in node["matrix"])
    tx, ty, tz = node.get("translation", (0.0, 0.0, 0.0))
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    sx, sy, sz = node.get("scale", (1.0, 1.0, 1.0))
    return ((1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0.0,
            2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0.0,
            2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0.0,
            tx, ty, tz, 1.0)


def transform(matrix: tuple, point: tuple) -> tuple:
    x, y, z = point
    return tuple(matrix[row] * x + matrix[4 + row] * y + matrix[8 + row] * z + matrix[12 + row] for row in range(3))


def is_identity(node: dict, epsilon: float = 1e-5) -> bool:
    return all(abs(a - b) <= epsilon for a, b in zip(node_matrix(node), IDENTITY))


# --------------------------------------------------------------------------------------- measuring
def image_info(gltf: Gltf, image: dict) -> dict:
    from . import images

    name = image.get("name") or image.get("uri", "")
    if "bufferView" in image:
        view = gltf.doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        data = gltf.buffers[view["buffer"]][start:start + view["byteLength"]]
    elif image.get("uri", "").startswith("data:"):
        data = base64.b64decode(image["uri"].split(",", 1)[1])
    else:
        return {"name": name, "external": image.get("uri", "")}
    return {"name": name, **(images.info(data) or {"format": "unknown"})}


def animation_info(gltf: Gltf, animation: dict, roots: set[int]) -> dict:
    duration, fps, uniform, loop_error, root_travel = 0.0, 0.0, True, 0.0, 0.0
    for channel in animation.get("channels", []):
        sampler = animation["samplers"][channel["sampler"]]
        times, _ = gltf.read(sampler["input"], 4096)
        values, width = gltf.read(sampler["output"])
        if not times:
            continue
        duration = max(duration, times[-1])
        steps = [b - a for a, b in zip(times, times[1:])]
        if steps:
            step = sorted(steps)[len(steps) // 2]
            fps = fps or (1.0 / step if step > 0 else 0.0)
            uniform = uniform and all(abs(s - step) <= 1e-4 for s in steps)
        if sampler.get("interpolation") == "CUBICSPLINE":  # in-tangent, value, out-tangent per key
            values, per_key = values, width * 3
            first, last = values[width:2 * width], values[-2 * width:-width]
        else:
            per_key = width
            first, last = values[:width], values[-width:]
        if len(values) < per_key * 2:
            continue
        path = channel.get("target", {}).get("path")
        if path == "rotation" and sum(a * b for a, b in zip(first, last)) < 0:
            last = tuple(-v for v in last)  # q and -q are the same rotation
        loop_error = max(loop_error, max(abs(a - b) for a, b in zip(first, last)))
        if path == "translation" and channel["target"].get("node") in roots:
            root_travel = max(root_travel, math.hypot(last[0] - first[0], last[2] - first[2]))
    return {"name": animation.get("name", ""), "duration": round(duration, 5), "fps": round(fps, 3),
            "uniformKeys": uniform, "channels": len(animation.get("channels", [])),
            "loopError": round(loop_error, 6), "rootTravel": round(root_travel, 5)}


def measure(gltf: Gltf) -> dict:
    """What the rules ask about a file. Raises GltfError where the file contradicts itself."""
    doc = gltf.doc
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    scene = scenes[doc.get("scene", 0)] if scenes else {"nodes": []}
    roots = list(scene.get("nodes", []))
    low, high = [math.inf] * 3, [-math.inf] * 3
    triangles = vertices = primitives = degenerate = sampled = 0
    missing = {"NORMAL": 0, "TEXCOORD_0": 0, "TANGENT": 0}
    normal_mapped = {i for i, m in enumerate(doc.get("materials", [])) if "normalTexture" in m}
    names = [n.get("name", "") for n in nodes if n.get("name")] + [m.get("name", "") for m in doc.get("meshes", [])
                                                                    if m.get("name")]
    stack = [(index, IDENTITY) for index in roots]
    visited = 0
    while stack:
        index, parent = stack.pop()
        visited += 1
        if visited > len(nodes) + 1:
            raise GltfError("the node hierarchy has a cycle")
        try:
            node = nodes[index]
        except IndexError as error:
            raise GltfError(f"node {index} does not exist") from error
        matrix = multiply(parent, node_matrix(node))
        stack += [(child, matrix) for child in node.get("children", [])]
        if "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]].get("primitives", []):
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes:
                raise GltfError("a primitive has no POSITION")
            accessor = doc["accessors"][attributes["POSITION"]]
            if "min" not in accessor or "max" not in accessor:
                raise GltfError("a POSITION accessor has no min / max")
            corners = [(x, y, z) for x in (accessor["min"][0], accessor["max"][0])
                       for y in (accessor["min"][1], accessor["max"][1])
                       for z in (accessor["min"][2], accessor["max"][2])]
            for corner in corners:
                point = transform(matrix, corner)
                low = [min(a, b) for a, b in zip(low, point)]
                high = [max(a, b) for a, b in zip(high, point)]
            primitives += 1
            vertices += accessor["count"]
            mode = primitive.get("mode", 4)
            count = doc["accessors"][primitive["indices"]]["count"] if "indices" in primitive else accessor["count"]
            if mode == 4:
                triangles += count // 3
            elif mode in (5, 6):
                triangles += max(0, count - 2)
            for name in ("NORMAL", "TEXCOORD_0"):
                missing[name] += name not in attributes
            if primitive.get("material") in normal_mapped and "TANGENT" not in attributes:
                missing["TANGENT"] += 1
            if mode == 4 and sampled < SAMPLED_TRIANGLES:
                take = min(count // 3, SAMPLED_TRIANGLES - sampled)
                positions, _ = gltf.read(attributes["POSITION"])
                indices = gltf.read(primitive["indices"], take * 3)[0] if "indices" in primitive else range(take * 3)
                for t in range(take):
                    a, b, c = (positions[i * 3:i * 3 + 3] for i in indices[t * 3:t * 3 + 3])
                    if len(a) < 3 or len(b) < 3 or len(c) < 3:
                        raise GltfError("an index points past the vertices")
                    u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
                    v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
                    cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
                    degenerate += cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2] < 1e-20
                sampled += take
    materials = []
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        materials.append({
            "name": material.get("name", ""),
            "baseColor": list(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0)))[:3],
            "metallic": pbr.get("metallicFactor", 1.0), "roughness": pbr.get("roughnessFactor", 1.0),
            "emissive": list(material.get("emissiveFactor", (0.0, 0.0, 0.0))),
            "textured": sorted(key for key in ("baseColorTexture", "metallicRoughnessTexture") if key in pbr)
            + sorted(key for key in ("normalTexture", "occlusionTexture", "emissiveTexture") if key in material),
        })
    skeleton_roots = set(roots) | {skin.get("skeleton", skin["joints"][0]) for skin in doc.get("skins", [])
                                   if skin.get("joints")}
    has_bounds = primitives > 0
    return {
        "generator": doc.get("asset", {}).get("generator", ""),
        "scenes": len(scenes), "roots": [nodes[i].get("name", "") for i in roots if i < len(nodes)],
        "rootIdentity": all(is_identity(nodes[i]) for i in roots if i < len(nodes)),
        "nodes": len(nodes), "meshes": len(doc.get("meshes", [])), "primitives": primitives,
        "triangles": triangles, "vertices": vertices,
        "min": [round(v, 5) for v in low] if has_bounds else [0.0] * 3,
        "max": [round(v, 5) for v in high] if has_bounds else [0.0] * 3,
        "size": [round(b - a, 5) for a, b in zip(low, high)] if has_bounds else [0.0] * 3,
        "missing": missing, "degenerate": degenerate, "sampledTriangles": sampled, "names": names,
        "materials": materials, "images": [image_info(gltf, image) for image in doc.get("images", [])],
        "bones": max((len(skin.get("joints", [])) for skin in doc.get("skins", [])), default=0),
        "animations": [animation_info(gltf, a, skeleton_roots) for a in doc.get("animations", [])],
    }


# --------------------------------------------------------------------------------------- writing
def write_glb(path: Path, doc: dict, binary: bytes) -> None:
    text = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text
    if binary:
        chunks += struct.pack("<II", len(binary), 0x004E4942) + binary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)


class Builder:
    """Collects buffer views and accessors for a file a script writes."""

    def __init__(self, generator: str):
        self.doc = {"asset": {"version": "2.0", "generator": generator}, "buffers": [{}], "bufferViews": [],
                    "accessors": []}
        self.binary = bytearray()

    def view(self, data: bytes, target: int | None = None) -> int:
        self.binary += b"\0" * (-len(self.binary) % 4)
        entry = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
        if target:
            entry["target"] = target
        self.binary += data
        self.doc["bufferViews"].append(entry)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, values: list[float] | list[int], kind: str, component: int = 5126,
                 target: int | None = 34962) -> int:
        code, _, _ = COMPONENTS[component]
        width = WIDTHS[kind]
        entry = {"bufferView": self.view(struct.pack(f"<{len(values)}{code}", *values), target),
                 "componentType": component, "count": len(values) // width, "type": kind}
        if kind == "VEC3" or (kind == "SCALAR" and component == 5126):
            entry["min"] = [min(values[i::width]) for i in range(width)]
            entry["max"] = [max(values[i::width]) for i in range(width)]
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1

    def image(self, name: str, png: bytes) -> int:
        self.doc.setdefault("images", []).append({"name": name, "mimeType": "image/png", "bufferView": self.view(png)})
        self.doc.setdefault("samplers", [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}])
        self.doc.setdefault("textures", []).append({"sampler": 0, "source": len(self.doc["images"]) - 1})
        return len(self.doc["textures"]) - 1

    def write(self, path: Path) -> None:
        self.doc["buffers"][0]["byteLength"] = len(self.binary) + (-len(self.binary) % 4)
        write_glb(path, self.doc, bytes(self.binary))
