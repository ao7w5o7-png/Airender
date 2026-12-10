"""The forest's oaks, hazels and meadow (docs/architecture.md §8.31), made in Blender from the photos photos.json
names: leaves cut out of photos into each species' atlas (treephoto.py), bark and turf made into repeating textures,
the plants grown by space colonisation (treegrow.py, species.py). Writes a .glb the renderer loads (Vegetation.cpp):
an object per plant form, all at the origin (Oak_A, Oak_B, Oak_C, Hazel_A, Hazel_B: bark tubes and leaf cards), and
Ground_Meadow, a square metre that carries the meadow's material.

    blender --background --factory-startup --python build_trees.py -- --photos DIR --output X.glb [--blend X.blend]
        [--preview Y.glb]

A leaf card is one leaf (two triangles, their normals leaning as a folded leaf's) cut out by its texture's alpha. The
atlas holds each leaf's upper side and, to its right in the same layout, its underside: a back face reads the texture
`undersideOffset` further along u (a material extra, with `translucency`, the share of the diffuse light a leaf lets
through). The plants' meshes carry `leafCards` (a mesh extra): clustered, their levels of detail aggregate the cards.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ in the source tree
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lilies"))
sys.path.insert(0, os.path.join(HERE, "..", "leaves"))
sys.path.insert(0, HERE)
import species  # noqa: E402
import treegrow as tg  # noqa: E402
import treephoto as tp  # noqa: E402

SIZE = 512  # an atlas tile's texels across (one side of a leaf)
FINE = 1024  # the outline's texels across a tile
COLUMNS = 2  # leaves side by side in an atlas (each two tiles wide: upper side, underside)
CUTOFF = 0.5  # the leaves' alpha cutoff (glTF MASK's default, which the exporter writes)
# Leaf cards (card_templates): the "rectangle" round a blade, or the "quad" round what the alpha test keeps (its
# draws 6% faster, but its distant canopies' aggregates further from full detail: docs/architecture.md §8.31).
CARDS = "rectangle"
TRANSLUCENCY = {"oak": 0.3, "hazel": 0.35}
# The forms grown: species, form, seed, and the looks of its leaves (atlas entries; all where None).
PLANTS = [("oak", "A", 11, None), ("oak", "B", 23, ("summer", "dark")), ("oak", "C", 37, ("summer", "pale")),
          ("hazel", "A", 21, None), ("hazel", "B", 43, None)]


# ------------------------------------------------------------------------------------------------
# Blender data (as build_leaves.py's)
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


def make_image(name, rgb, colour=True, alpha=None):
    height, width = rgb.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=alpha is not None)
    image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    rgba = np.ones((height, width, 4), np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    if alpha is not None:
        rgba[..., 3] = np.clip(alpha, 0.0, 1.0)
        image.alpha_mode = "STRAIGHT"
    image.pixels.foreach_set(rgba[::-1].ravel())
    image.file_format = "PNG"
    image.pack()
    return image


def normal_image(name, normal):
    """treephoto's normals (x right, y down the image) as a glTF normal map (green up)."""
    encoded = np.stack([0.5 + 0.5 * normal[..., 0], 0.5 - 0.5 * normal[..., 1], 0.5 + 0.5 * normal[..., 2]], axis=2)
    return make_image(name, encoded, colour=False)


def surface_image(name, roughness):
    """glTF's metallic-roughness texture: roughness in green, no metal in blue."""
    return make_image(name, np.stack([np.ones_like(roughness), roughness, np.zeros_like(roughness)], axis=2),
                      colour=False)


def make_material(name, albedo, normal, surface, cutout=False, extras=None):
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
    if cutout:
        # glTF's alphaMode MASK at 0.5: the exporter reads a rounded alpha so.
        clip = nodes.new("ShaderNodeMath")
        clip.operation = "ROUND"
        links.new(colour.outputs["Alpha"], clip.inputs[0])
        links.new(clip.outputs["Value"], bsdf.inputs["Alpha"])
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
    material.use_backface_culling = False
    if extras:
        material["airender"] = extras  # glTF extras the renderer reads (SceneFiles.cpp)
    return material


def make_mesh(name, positions, triangles, loop_uvs, material_index, materials, normals=None):
    """A mesh of triangles (vertex indices), glTF texture coordinates per corner (v down), a material per triangle
    and, where given, a normal per vertex."""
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
    uv = np.asarray(loop_uvs, np.float32).reshape(-1, 2).copy()
    uv[:, 1] = 1.0 - uv[:, 1]  # Blender's v runs up
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
    for m in materials:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", np.asarray(material_index, np.int32))
    mesh.shade_smooth()
    mesh.validate()
    if normals is not None:
        mesh.normals_split_custom_set_from_vertices(np.asarray(normals, np.float32).reshape(-1, 3).tolist())
    return mesh


def export(path, objects):
    """The objects as a .glb (+y up), with material extras, and only what this Blender's exporter takes of our
    options."""
    for obj in bpy.context.scene.objects:
        obj.select_set(obj in objects)
    wanted = dict(filepath=str(path), export_format="GLB", export_yup=True, export_apply=True,
                  export_texcoords=True, export_normals=True, export_tangents=False, export_materials="EXPORT",
                  export_image_format="AUTO", export_cameras=False, export_lights=False, export_extras=True,
                  export_animations=False, use_selection=True)
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in wanted.items() if k in known})


# ------------------------------------------------------------------------------------------------
# Leaves into atlases
# ------------------------------------------------------------------------------------------------


def card_templates(leaf, alpha, column, row, width, height, cards):
    """The card of a leaf in its atlas entry (texels from (column, row)), and its mirror image (the same texels on a
    card turned over across its midrib: another leaf, as far as anyone can tell). `cards` "rectangle": the rectangle
    round the blade (treephoto.fit_card); "quad": the quadrilateral in its plane round all the alpha test keeps of the
    entry's tile `alpha` (as the atlas holds it; treephoto.fit_quad)."""
    rect = leaf.card
    centre, extent = leaf.tile.centre, leaf.tile.extent
    xz = rect
    if cards == "quad":
        texels = (rect - np.asarray(centre)) / (2.0 * extent) * SIZE + 0.5 * SIZE  # (column, row) in the tile
        quad = tp.fit_quad(alpha, texels, CUTOFF)
        xz = (quad / SIZE - 0.5) * (2.0 * extent) + np.asarray(centre)
    tu = (xz[:, 0] - centre[0]) / (2.0 * extent) + 0.5
    tv = (xz[:, 1] - centre[1]) / (2.0 * extent) + 0.5
    uv = np.stack([(column + tu * SIZE) / width, (row + tv * SIZE) / height], axis=1)
    stalk = (float(rect[0, 0]), 0.0)  # the card's base on the midrib: where it meets its twig
    mirror_rect = rect[[3, 2, 1, 0]] * np.array([1.0, -1.0])
    if cards != "quad":
        return [tg.LeafCard(xz, uv, stalk), tg.LeafCard(mirror_rect, uv[[3, 2, 1, 0]], stalk)]
    # The mirror image's corners reversed (clockwise again), from the one at the base.
    order = [0, 3, 2, 1]
    mirror = xz[order] * np.array([1.0, -1.0])
    return [tg.LeafCard(xz, uv, stalk, rect, tp.card_weights(rect, xz)),
            tg.LeafCard(mirror, uv[order], stalk, mirror_rect, tp.card_weights(mirror_rect, mirror))]


def make_atlas(name, leaves, translucency, cards):
    """An atlas of `leaves` ((look, Leaf) pairs) and its material; the card templates per look (card_templates)."""
    rows = (len(leaves) + COLUMNS - 1) // COLUMNS
    width, height = COLUMNS * 2 * SIZE, rows * SIZE
    albedo = np.zeros((height, width, 3), np.float32)
    alpha = np.zeros((height, width), np.float32)
    normal = np.zeros((height, width, 3), np.float32)
    normal[..., 2] = 1.0
    rough = np.ones((height, width), np.float32)
    entries = []
    for k, (look, leaf) in enumerate(leaves):
        r, c = divmod(k, COLUMNS)
        y0, x0 = r * SIZE, c * 2 * SIZE
        albedo[y0:y0 + SIZE, x0:x0 + 2 * SIZE] = leaf.albedo
        normal[y0:y0 + SIZE, x0:x0 + 2 * SIZE] = leaf.normal
        rough[y0:y0 + SIZE, x0:x0 + 2 * SIZE] = leaf.roughness
        f = FINE // SIZE
        coverage = leaf.coverage.reshape(SIZE, f, SIZE, f).mean(axis=(1, 3))
        alpha[y0:y0 + SIZE, x0:x0 + SIZE] = coverage
        alpha[y0:y0 + SIZE, x0 + SIZE:x0 + 2 * SIZE] = coverage
        entries.append((look, leaf, x0, y0))
    material = make_material(name, make_image(f"{name}_color", albedo, alpha=alpha),
                             normal_image(f"{name}_normal", normal), surface_image(f"{name}_surface", rough),
                             cutout=True, extras={"translucency": translucency, "undersideOffset": SIZE / width})
    alpha = np.round(np.clip(alpha, 0.0, 1.0) * 255.0) / 255.0  # the cards fit what the atlas holds (bytes)
    templates = {}
    for look, leaf, x0, y0 in entries:
        templates.setdefault(look, []).extend(
            card_templates(leaf, alpha[y0:y0 + SIZE, x0:x0 + SIZE], x0, y0, width, height, cards))
    return material, templates, (width, height)


# ------------------------------------------------------------------------------------------------
# Plants
# ------------------------------------------------------------------------------------------------


def plant_object(name, plant, materials, bark_slots, leaf_slot):
    """A Blender object of a plant: its tubes (bark_slots: material slot per bark) and its leaf cards."""
    positions, normals, triangles, corner_uvs, bark = plant.tubes.arrays()
    card_positions, card_uvs, card_normals = plant.cards
    n = len(card_positions)
    corners = card_positions.shape[1]
    card_tri = (tg.card_triangles()[None, :, :] + corners * np.arange(n)[:, None, None]).reshape(-1, 3)
    all_positions = np.concatenate([positions, card_positions.reshape(-1, 3)])
    all_triangles = np.concatenate([triangles, card_tri + len(positions)])
    loop_uvs = np.concatenate([corner_uvs.reshape(-1, 2), card_uvs.reshape(-1, 2)[card_tri.ravel()]])
    index = np.concatenate([np.asarray(bark_slots)[bark], np.full(len(card_tri), leaf_slot)])
    all_normals = np.concatenate([normals, card_normals.reshape(-1, 3)])
    mesh = make_mesh(name, all_positions, all_triangles, loop_uvs, index, materials, all_normals)
    mesh["airender"] = {"leafCards": True}  # a mesh extra: clustered, its cut out cards aggregate (ClusterLeafCards.h)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    print(f"trees: {name}: {len(triangles)} bark and {len(card_tri)} leaf triangles, {n} leaves; {plant.summary}",
          flush=True)
    return obj


def ground_object(name, material, extent):
    """A quad as wide as the ground material's textures span (the loader reads the metres from its width)."""
    h = 0.5 * extent
    positions = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    mesh = make_mesh(name, positions, triangles, uv[triangles.ravel()], np.zeros(2), [material])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="build_trees.py")
    parser.add_argument("--photos", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--preview", type=Path, help="also a .glb with the plants in a row, to look at them")
    parser.add_argument("--cards", choices=("quad", "rectangle"), default=CARDS,
                        help="leaf cards: quadrilaterals round what the alpha test keeps, or rectangles round blades")
    args = parser.parse_args(argv)
    args.photos = args.photos.resolve()  # Blender reads relative paths from the .blend file's folder
    args.output = args.output.resolve()
    manifest = json.loads((Path(HERE) / "photos.json").read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    photos = {}

    def photo(key):
        if key not in photos:
            print(f"trees: reading {key}", flush=True)
            photos.clear()  # one at a time: they take hundreds of MB as floats
            photos[key] = load_photo(args.photos / f"{key}.jpg")
        return photos[key]

    # Leaves, per species, into atlases.
    by_species = {}
    for name, spec in sorted(manifest["leaves"].items(), key=lambda kv: (kv[1]["photo"], kv[0])):
        for look, colours in spec["looks"].items():
            print(f"trees: leaf {name} {look}", flush=True)
            leaf = tp.make_leaf(photo(spec["photo"]), {**spec, **colours}, SIZE, FINE)
            by_species.setdefault(spec["species"], []).append((look, leaf))
    atlases = {}
    for kind, leaves in sorted(by_species.items()):
        material, templates, size = make_atlas(f"{kind.capitalize()}Leaves", leaves, TRANSLUCENCY[kind], args.cards)
        atlases[kind] = (material, templates)
        print(f"trees: {kind} atlas {size[0]} x {size[1]}, {len(leaves)} leaves", flush=True)

    # Surfaces.
    surfaces = {}
    for name, spec in manifest["surfaces"].items():
        print(f"trees: surface {name}", flush=True)
        s = tp.make_surface(photo(spec["photo"]), spec, spec.get("size", 1024))
        surfaces[name] = make_material(name, make_image(f"{name}_color", s.albedo),
                                       normal_image(f"{name}_normal", s.normal),
                                       surface_image(f"{name}_surface", s.roughness))
    photos.clear()

    objects = []
    for kind, form, seed, looks in PLANTS:
        material, templates = atlases[kind]
        chosen = [t for look, ts in templates.items() if looks is None or look in looks for t in ts]
        plant = species.grow(kind, form, seed, chosen)
        if kind == "oak":
            slots, bark_slots, leaf_slot = [surfaces["OakBark"], surfaces["OakBarkYoung"], material], [0, 1], 2
        else:
            slots, bark_slots, leaf_slot = [surfaces["HazelBark"], material], [0, 0], 1
        objects.append(plant_object(f"{kind.capitalize()}_{form}", plant, slots, bark_slots, leaf_slot))
    objects.append(ground_object("Ground_Meadow", surfaces["Meadow"], manifest["surfaces"]["Meadow"]["extent"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.output, objects)
    if args.blend:
        bpy.context.preferences.filepaths.save_version = 0  # no .blend1 copy of the last build beside it
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()), compress=True)
    if args.preview:
        for i, obj in enumerate(objects[:-1]):
            obj.location = (i * 14.0 - 28.0, 0.0, 0.0)
        export(args.preview.resolve(), objects[:-1])
    # What the photos' licences ask: their authors named beside what is made of them, and what was changed.
    credits = ["Made from these photos by tools/blender/trees/build_trees.py (leaves cut out of them and recoloured,",
               "their undersides or upper sides derived; bark and turf cropped, evened out and made to repeat):", ""]
    for key, p in manifest["photos"].items():
        credits.append(f"{key}: {p['page']}, by {p['author']}, {p['license']}")
    (args.output.parent / "CREDITS.txt").write_text("\n".join(credits) + "\n", encoding="utf-8")
    print(f"trees: wrote {args.output}", flush=True)


main()
