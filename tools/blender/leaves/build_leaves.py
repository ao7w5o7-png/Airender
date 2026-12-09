"""Fallen leaves' templates made from photos (docs/architecture.md §8.28): dry leaves of six trees in one glTF file,
which LoadLeafTemplates (Dynamics.cpp) loads for the leaves the wind blows about. Blender's Python:

  blender --background --factory-startup --python build_leaves.py -- --photos DIR --output leaves.glb
          [--blend leaves.blend] [--preview preview.glb]

`python3 tools/air.py fetch-scenes leaves` runs it after downloading photos.json's photos into DIR. A leaf's textures
and outline are cut out of its photo (leafphoto.make_leaf); its shape is modelled here: the outline triangulated
with points inside it, then curled as a leaf curls drying (cupped, bowed, folded along its midrib, twisted, its rim
rolled up, crinkled, its stalk lifted). Deterministic: the same photos make the same file.

Every template is a mesh named DryLeaf_<leaf>_<colour>_<i> (as many as its `shapes` in photos.json, 2) at its real
size in metres, glTF's +y up (Blender's +z): lying in the x-z plane, its midrib along +x from the blade's base at the
origin towards its tip, its stalk along -x, its upper side towards +y. It has two layers 0.25 mm apart, the upper
side's (the left half of its material's textures) and the underside's (the right half), and one material per
colour, LeafPhoto_<leaf>_<colour>. --preview writes them laid out on the ground under the sun, with a camera, for a
look with `aircli render --scene preview.glb`.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

sys.dont_write_bytecode = True  # no __pycache__ in the source tree
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lilies"))
sys.path.insert(0, HERE)
import leafphoto as lf  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
THICKNESS = 0.00025  # between the layers, metres
FINE = 1024  # the outline's texels across a tile
SPACING = FINE / 15.0  # the points inside the outline, texels apart


# ------------------------------------------------------------------------------------------------
# Blender data (as build_lilies.py's)
# ------------------------------------------------------------------------------------------------


def load_photo(path):
    """A photo as sRGB-encoded floats, rows from the top (Blender keeps the bottom row first)."""
    image = bpy.data.images.load(str(path), check_existing=False)
    width, height = image.size
    pixels = np.empty(width * height * image.channels, np.float32)
    image.pixels.foreach_get(pixels)
    channels = image.channels
    bpy.data.images.remove(image)
    return pixels.reshape(height, width, channels)[::-1, :, :3].copy()


def make_image(name, rgb, colour=True):
    height, width = rgb.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=False)
    image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    rgba = np.ones((height, width, 4), np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    image.pixels.foreach_set(rgba[::-1].ravel())
    image.file_format = "PNG"
    image.pack()
    return image


def normal_image(name, normal):
    """leafphoto's normals (x right, y down the image) as a glTF normal map (green up)."""
    encoded = np.stack([0.5 + 0.5 * normal[..., 0], 0.5 - 0.5 * normal[..., 1], 0.5 + 0.5 * normal[..., 2]], axis=2)
    return make_image(name, encoded, colour=False)


def surface_image(name, roughness):
    """glTF's metallic-roughness texture: roughness in green, no metal in blue."""
    return make_image(name, np.stack([np.ones_like(roughness), roughness, np.zeros_like(roughness)], axis=2),
                      colour=False)


def make_material(name, albedo, normal, surface):
    material = bpy.data.materials.new(name)
    try:
        material.use_nodes = True  # always so from Blender 5
    except AttributeError:
        pass
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nodes.clear()
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    colour = nodes.new("ShaderNodeTexImage")
    colour.image = albedo
    links.new(colour.outputs["Color"], bsdf.inputs["Base Color"])
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = surface
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(texture.outputs["Color"], split.inputs["Color"])
    links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = normal
    bump = nodes.new("ShaderNodeNormalMap")
    links.new(texture.outputs["Color"], bump.inputs["Color"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def make_mesh(name, positions, uvs, triangles, material):
    positions = np.asarray(positions, np.float32)
    triangles = np.asarray(triangles, np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(positions))
    mesh.vertices.foreach_set("co", positions.ravel())
    mesh.loops.add(triangles.size)
    mesh.loops.foreach_set("vertex_index", triangles.ravel())
    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set("loop_start", np.arange(0, triangles.size, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", np.asarray(uvs, np.float32)[triangles.ravel()].ravel())
    mesh.materials.append(material)
    mesh.shade_smooth()
    mesh.validate()
    return mesh


def facing(positions, triangles, direction):
    """The triangles turned, where needed, so that their normals point along `direction`."""
    p = positions[triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    flip = n @ direction < 0.0
    out = triangles.copy()
    out[flip] = out[flip][:, ::-1]
    return out


def vertex_normals(positions, triangles):
    p = positions[triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    sums = np.zeros_like(positions)
    for k in range(3):
        np.add.at(sums, triangles[:, k], n)
    return sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------------------------
# A leaf's shape
# ------------------------------------------------------------------------------------------------


def distance_to(points, outline):
    """Each point's distance to a closed polyline."""
    a, b = outline, np.roll(outline, -1, axis=0)
    ab = b - a
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("pij,ij->pi", ap, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)[None, :], 0.0, 1.0)
    gap = ap - t[..., None] * ab[None, :, :]
    return np.sqrt(np.einsum("pij,pij->pi", gap, gap).min(axis=1))


def flat_leaf(leaf):
    """The leaf's outline triangulated with a hexagonal grid of points inside it: its points (x, z, frame metres), its
    triangles and the outline (frame metres)."""
    outline = lf.subdivide(lf.simplify(lf.contour(leaf.coverage), 1.5), 0.6 * SPACING)
    inner = lf.interior_points(leaf.coverage, SPACING, 0.45 * SPACING)
    texels = np.concatenate([outline, inner])
    x, z = leaf.tile.point(texels[:, 0], texels[:, 1], FINE)
    points = [Vector((float(a), float(b))) for a, b in zip(x, z)]
    # 1: the triangles inside the outline (a face of the constraints), which it may split where it crosses itself.
    verts, _, faces, _, _, _ = delaunay_2d_cdt(points, [], [list(range(len(outline)))], 1, 1e-7)
    xz = np.array([(v.x, v.y) for v in verts], np.float64)
    triangles = np.array([f for f in faces if len(f) == 3], np.int64)
    used = np.unique(triangles)
    remap = np.full(len(xz), -1, np.int64)
    remap[used] = np.arange(len(used))
    return xz[used], remap[triangles], np.stack(leaf.tile.point(outline[:, 0], outline[:, 1], FINE), axis=1)


def curl(xz, outline, stalk_at, length, rng, strength):
    """Heights (metres) of a leaf's points: as it curls drying, more with `strength` (1 typical). The blade cups
    across its midrib and folds along it, bows along it, twists, rolls its rim up and crinkles; the stalk rises from
    the base."""
    x, z = xz[:, 0], xz[:, 1]
    s = x / length
    t = z / max(float(np.abs(outline[:, 1]).max()), 1e-6)
    cup = rng.uniform(0.02, 0.09)
    fold = rng.uniform(0.0, 0.05)
    bow = rng.uniform(-0.02, 0.06)
    twist = rng.uniform(-0.05, 0.05)
    roll = rng.uniform(0.0, 0.05)
    h = cup * t * t + fold * np.sqrt(t * t + 0.004) + bow * (2.0 * s - 1.0) ** 2 + twist * (s - 0.5) * t
    rim = np.clip(1.0 - distance_to(xz, outline) / (0.12 * length), 0.0, 1.0)
    h += roll * rim * rim
    for _ in range(5):
        wave = 2.0 * math.pi / rng.uniform(0.18, 0.4)
        a = rng.uniform(0.0, 2.0 * math.pi)
        h += rng.uniform(0.002, 0.006) * np.sin(wave * (s * math.cos(a) + t * math.sin(a)) + rng.uniform(0, 6.3))
    h = strength * h * length
    stalk = stalk_at(x, z)
    h += np.where(stalk, rng.uniform(0.08, 0.3) * np.maximum(-x, 0.0), 0.0)
    return h


def leaf_template(leaf, flat, length, rng, strength):
    """A template's positions (Blender's axes), UVs and triangles: the leaf curled, its upper side and its
    underside."""
    xz, triangles, outline = flat
    fine_stalk = lf.lp.dilate(leaf.stalk, 3)

    def stalk_at(x, z):
        c, r = leaf.tile.texel(x, z, FINE)
        c = np.clip(np.rint(c).astype(np.int64), 0, FINE - 1)
        r = np.clip(np.rint(r).astype(np.int64), 0, FINE - 1)
        return fine_stalk[r, c] & (x < 0.0)

    h = curl(xz, outline, stalk_at, length, rng, strength)
    # The frame's (x, height, z) is glTF's (x, y, z): Blender's (x, -z, height).
    top = np.stack([xz[:, 0], -xz[:, 1], h], axis=1)
    triangles = facing(top, triangles, UP)
    bottom = top - vertex_normals(top, triangles) * THICKNESS
    size = leaf.albedo.shape[0]
    c, r = leaf.tile.texel(xz[:, 0], xz[:, 1], size)
    u, v = (c + 0.5) / size * 0.5, 1.0 - (r + 0.5) / size
    positions = np.concatenate([top, bottom])
    uvs = np.concatenate([np.stack([u, v], axis=1), np.stack([u + 0.5, v], axis=1)])
    return positions, uvs, np.concatenate([triangles, triangles[:, ::-1] + len(top)])


# ------------------------------------------------------------------------------------------------
# The build
# ------------------------------------------------------------------------------------------------


def export(path, cameras):
    """The scene as a .glb (+y up), with only what the exporter of this Blender takes among our options."""
    wanted = dict(filepath=str(path), export_format="GLB", export_yup=True, export_apply=True,
                  export_texcoords=True, export_normals=True, export_tangents=False, export_materials="EXPORT",
                  export_image_format="AUTO", export_cameras=cameras, export_lights=cameras, export_extras=False,
                  export_animations=False, use_selection=False)
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in wanted.items() if k in known})


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="build_leaves.py")
    parser.add_argument("--photos", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args(argv)
    args.photos = args.photos.resolve()  # Blender reads relative paths from the .blend file's folder
    args.output = args.output.resolve()
    manifest = json.loads((Path(HERE) / "photos.json").read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.context.scene.collection
    photos = {}

    def photo(key):
        if key not in photos:
            print(f"leaves: reading {key}", flush=True)
            photos.clear()  # one at a time: they take hundreds of MB as floats
            photos[key] = load_photo(args.photos / f"{key}.jpg")
        return photos[key]

    objects = []
    leaves = sorted(manifest["leaves"].items(), key=lambda kv: (kv[1]["photo"], kv[0]))
    for i, (name, spec) in enumerate(leaves):
        for j, (colour, look) in enumerate(spec["colours"].items()):
            key = f"{name}_{colour}"
            print(f"leaves: {key}", flush=True)
            leaf = lf.make_leaf(photo(spec["photo"]), {**spec, **look}, fine=FINE)
            material = make_material(f"LeafPhoto_{key}", make_image(f"LeafPhoto_{key}_color", leaf.albedo),
                                     normal_image(f"LeafPhoto_{key}_normal", leaf.normal),
                                     surface_image(f"LeafPhoto_{key}_surface", leaf.roughness))
            flat = flat_leaf(leaf)
            for v in range(spec.get("shapes", 2)):
                rng = np.random.default_rng(5000 + 100 * i + 10 * j + v)
                positions, uvs, triangles = leaf_template(leaf, flat, spec["length"], rng, 0.7 + 0.6 * v)
                template = f"DryLeaf_{key}_{v}"
                obj = bpy.data.objects.new(template, make_mesh(template, positions, uvs, triangles, material))
                collection.objects.link(obj)
                objects.append(obj)
                print(f"leaves: {template}: {len(positions)} vertices, {len(triangles)} triangles", flush=True)
    photos.clear()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.output, cameras=False)
    if args.blend:
        bpy.context.preferences.filepaths.save_version = 0  # no .blend1 copy of the last build beside it
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()), compress=True)
    if args.preview:
        # In rows on grey ground under an afternoon sun, seen from above at a slant.
        columns = 5
        for i, obj in enumerate(objects):
            obj.location = ((i % columns) * 0.16 - 0.32, -(i // columns) * 0.16 + 0.24, 0.0)
        ground = bpy.data.materials.new("PreviewGround")
        try:
            ground.use_nodes = True
        except AttributeError:
            pass
        bsdf = next(n for n in ground.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (0.12, 0.12, 0.11, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.9
        bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, -0.002))
        bpy.context.active_object.data.materials.append(ground)
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", type="SUN"))
        sun.rotation_euler = (math.radians(40.0), 0.0, math.radians(35.0))
        collection.objects.link(sun)
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        camera.location = (0.0, -0.62, 0.62)
        camera.rotation_euler = (math.radians(42.0), 0.0, 0.0)
        camera.data.lens = 32.0
        collection.objects.link(camera)
        bpy.context.scene.camera = camera
        export(args.preview, cameras=True)
    # What the photos' licences ask: their authors named beside what is made of them.
    credits = ["Made from these photos by tools/blender/leaves/build_leaves.py:", ""]
    for key, p in manifest["photos"].items():
        credits.append(f"{key}: {p['page']}, by {p['author']}, {p['license']}")
    (args.output.parent / "CREDITS.txt").write_text("\n".join(credits) + "\n", encoding="utf-8")
    print(f"leaves: wrote {args.output}", flush=True)


main()
