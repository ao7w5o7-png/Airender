"""The harbor: a Mediterranean town on the terraced hillside of a bay at the end of the day, built in
Blender by this script (docs/architecture.md §8.25). Everything is generated with fixed seeds, the
textures too (harbor_textures.py): no assets.

    python3 tools/air.py blender-scene harbor

writes .deps/scenes/harbor/harbor.blend (open it in Blender to edit the scene) and harbor.glb, the
renderer's `harbor` scene: some 700 houses with windows, shutters, balconies and tiled or flat roofs
along terraced streets, a church with its tower and dome, a fort and a lighthouse on the headlands, a
quay with lamps, piers, a breakwater and moored boats, about 9000 instanced trees, rocks and shrubs, a
3.6 km terrain of 2.9 million triangles rising to mountains, the sea, a low sun and clouds.
"""

import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import harbor_detail as D  # noqa: E402
import harbor_textures  # noqa: E402

OUT = Path(sys.argv[sys.argv.index("--") + 1]).resolve() if "--" in sys.argv else HERE / "out"
START = time.monotonic()


def log(text):
    print(f"[harbor {time.monotonic() - START:6.1f} s] {text}", flush=True)


# --- The land: a bay facing south (-y), the town on its terraced north slope, mountains behind -------------
TOWN_HALF_WIDTH = 350.0  # |x| of the town and its quay
ROADS = (42.0, 88.0, 136.0, 190.0, 248.0)  # inland distances of the terraced streets
QUAY = 1.6  # height of the quay and the promenade
QUAY_OUT = 3.5  # the quay's wall stands this far out from the shore line (the terrain's grid falls behind it)
CHURCH = (0.0, 150.0)  # x, inland distance
WIDTH = 3600.0  # the terrain's square
SPACING = 3.0


def shore_y(x):
    return -300.0 + 380.0 * np.exp(-((np.asarray(x) / 450.0) ** 2))


def hash01(ix, iy, seed):
    h = (np.asarray(ix, np.int64) * 374761393 + np.asarray(iy, np.int64) * 668265263 + seed * 2654435761) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0x1000000)


def value_noise(x, y, seed):
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    xi, yi = xi.astype(np.int64), yi.astype(np.int64)
    a, b = hash01(xi, yi, seed), hash01(xi + 1, yi, seed)
    c, d = hash01(xi, yi + 1, seed), hash01(xi + 1, yi + 1, seed)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def fbm(x, y, octaves, seed):
    total, amplitude, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amplitude * (value_noise(x, y, seed + o) * 2 - 1)
        norm += amplitude
        x, y, amplitude = x * 2.03 + 17.1, y * 2.03 - 5.3, amplitude * 0.5
    return total / norm


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def raw_height(x, y):
    """The land before the town's terraces: x east, y north, metres; sea level 0."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    d = y - shore_y(x)
    ax = np.abs(x)
    town = 1.0 - smoothstep(TOWN_HALF_WIDTH - 40, TOWN_HALF_WIDTH + 140, ax)
    cliff = smoothstep(420, 560, ax)
    # The town's slope, gentler above it; headlands rising from cliffs.
    slope = QUAY + 0.30 * np.clip(d - 14.0, 0.0, 300.0) + 0.07 * np.maximum(d - 314.0, 0.0)
    hills = 26.0 * cliff * smoothstep(-6, 14, d) + 0.10 * np.maximum(d, 0) * cliff
    land = town * slope + (1 - town) * np.maximum(hills, 0.06 * d)
    ridge = 1.0 - np.abs(fbm(x / 900.0, y / 900.0, 5, 7))
    mountains = 330.0 * smoothstep(550, 1700, d) * (1 - smoothstep(1900, 2500, d)) * (0.4 + 0.6 * ridge)
    mountains *= 1.0 - smoothstep(1150, 1750, ax)
    rough = fbm(x / 160.0, y / 160.0, 5, 3) * (4.0 + 14.0 * smoothstep(250, 900, d) + 10.0 * cliff)
    rough *= 1.0 - 0.75 * town * (1 - smoothstep(250, 330, d))
    h = land + mountains + rough * smoothstep(0, 30, d)
    # Under water: the seabed falls away from the shore (the quay's wall stands at the town's shore).
    seabed = np.minimum(-3.0 + 0.08 * d, -0.4) - 6.0 * smoothstep(-20, -300, d)
    # The land sinks into the sea before the terrain's square ends (no edge in the air).
    edge = (1 - smoothstep(1350, 1720, ax)) * (1 - smoothstep(2350, 2650, y))
    land = np.maximum(h, 0.04 * d) * edge - 8.0 * (1 - edge)
    return np.where(d > 0, land, np.minimum(seabed, 0.12 * d))


def height(x, y):
    """The land with the town's flat promenade, terraced streets and the church square."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    h = raw_height(x, y)
    d = y - shore_y(x)
    inside = 1.0 - smoothstep(TOWN_HALF_WIDTH - 10, TOWN_HALF_WIDTH + 10, np.abs(x))
    promenade = inside * (1 - smoothstep(12, 18, d)) * smoothstep(-0.5, 0.0, d)
    h = h * (1 - promenade) + QUAY * promenade
    for road in ROADS:
        bench = inside * (1 - smoothstep(3.2, 6.5, np.abs(d - road)))
        h = h * (1 - bench) + raw_height(x, shore_y(x) + road) * bench
    cx, cd = CHURCH
    cy = shore_y(cx) + cd
    square = 1 - smoothstep(32, 46, np.hypot(x - cx, y - cy))
    return h * (1 - square) + float(raw_height(cx, cy)) * square


def inland(x, y):
    return np.asarray(y) - shore_y(x)


# --- Materials ---------------------------------------------------------------------------------------------
TEXTURE_DIR = OUT / "textures"
_images = {}


def texture_images(name):
    """The colour, normal and roughness images of a texture set, written as PNGs next to the scene."""
    if name in _images:
        return _images[name]
    color, normal, rough = harbor_textures.make(name, 1000 + len(_images))
    images = []
    for kind, data, colorspace in (("color", color, "sRGB"), ("normal", normal, "Non-Color"),
                                   ("rough", np.repeat(rough[..., None], 3, -1), "Non-Color")):
        h, w = data.shape[:2]
        image = bpy.data.images.new(f"{name}_{kind}", w, h, alpha=data.shape[-1] == 4)  # leaf cards cut out
        rgba = np.ones((h, w, 4), np.float32)
        rgba[..., :data.shape[-1]] = data
        image.pixels.foreach_set(rgba.ravel())
        image.filepath_raw = str(TEXTURE_DIR / f"{name}_{kind}.png")
        image.file_format = "PNG"
        image.save()
        image.colorspace_settings.name = colorspace
        images.append(image)
    _images[name] = images
    return images


def make_material(name, color=(0.8, 0.8, 0.8), texture=None, tile=2.0, roughness=0.5, metallic=0.0,
                  nits=0.0, emission=(1.0, 0.75, 0.45), cutout=False):
    """A Principled BSDF: `color` multiplies the texture set's colour (repeated every `tile` metres, whose
    roughness replaces `roughness`); `nits` of `emission`, in the add-on's 683 lumens per watt; `cutout`: the
    colour's alpha rounded cuts holes (glTF's alpha mask, the renderer's cutouts)."""
    m = bpy.data.materials.new(name)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if texture:
        color_image, normal_image, rough_image = texture_images(texture)
        coords = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (1.0 / tile,) * 3
        links.new(coords.outputs["UV"], mapping.inputs["Vector"])

        def image_node(image):
            node = nodes.new("ShaderNodeTexImage")
            node.image = image
            links.new(mapping.outputs["Vector"], node.inputs["Vector"])
            return node

        mix = nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*color, 1.0)
        color_node = image_node(color_image)
        links.new(color_node.outputs["Color"], mix.inputs["A"])
        if cutout:
            clip = nodes.new("ShaderNodeMath")
            clip.operation = "ROUND"
            links.new(color_node.outputs["Alpha"], clip.inputs[0])
            links.new(clip.outputs["Value"], bsdf.inputs["Alpha"])
        links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        links.new(image_node(rough_image).outputs["Color"], bsdf.inputs["Roughness"])
        normal_map = nodes.new("ShaderNodeNormalMap")
        links.new(image_node(normal_image).outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    if nits > 0:
        lum = 0.2126 * emission[0] + 0.7152 * emission[1] + 0.0722 * emission[2]
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = nits / (683.0 * lum)
    return m


def srgb(r, g, b):
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b))


# --- Geometry ---------------------------------------------------------------------------------------------
class Builder:
    """Collects polygons with a material each; UVs are each face's own plane in metres (u horizontal
    along it, v up its slope; on level faces x and y)."""

    def __init__(self):
        self.verts, self.faces, self.mats = [], [], []

    def poly(self, points, material):
        base = len(self.verts)
        self.verts.extend(points)
        self.faces.append(tuple(range(base, base + len(points))))
        self.mats.append(material)

    def box(self, lo, hi, material, frame=None, skip=""):
        """An axis box lo..hi in `frame` (a 4x4 Matrix); `skip` leaves faces out: x X y Y z Z."""
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        c = [Vector(p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))]
        if frame is not None:
            c = [frame @ p for p in c]
        for key, idx in (("y", (0, 1, 5, 4)), ("X", (1, 2, 6, 5)), ("Y", (2, 3, 7, 6)), ("x", (3, 0, 4, 7)),
                         ("Z", (4, 5, 6, 7)), ("z", (3, 2, 1, 0))):
            if key not in skip:
                self.poly([c[i] for i in idx], material)

    def mesh(self, name, materials):
        verts = np.asarray([tuple(v) for v in self.verts], np.float64)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts.tolist(), [], self.faces)
        for m in materials:
            mesh.materials.append(m)
        index = {m.name: i for i, m in enumerate(materials)}
        mesh.polygons.foreach_set("material_index", [index[m.name] for m in self.mats])
        planar_uvs(mesh)
        mesh.validate()
        return mesh


def planar_uvs(mesh):
    """Each face's own plane, in metres."""
    n = len(mesh.polygons)
    normals = np.empty(n * 3)
    mesh.polygons.foreach_get("normal", normals)
    normals = normals.reshape(n, 3)
    totals = np.empty(n, np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loop_verts = np.empty(len(mesh.loops), np.int64)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    nl = np.repeat(normals, totals, axis=0)
    level = np.abs(nl[:, 2]) > 0.97
    t = np.cross(np.array([0.0, 0.0, 1.0]), nl)
    t[level] = (1.0, 0.0, 0.0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(nl, t)
    b[level] = (0.0, 1.0, 0.0)
    p = co[loop_verts]
    uv = np.stack([np.einsum("ij,ij->i", p, t), np.einsum("ij,ij->i", p, b)], 1)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv.ravel())


def axis_uvs(mesh, scale=1.0):
    """The two axes beside each face's dominant one (curved meshes: no seam inside a side)."""
    n = len(mesh.polygons)
    normals = np.empty(n * 3)
    mesh.polygons.foreach_get("normal", normals)
    totals = np.empty(n, np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    loop_verts = np.empty(len(mesh.loops), np.int64)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    dominant = np.repeat(np.abs(normals.reshape(n, 3)).argmax(1), totals)
    p = co.reshape(-1, 3)[loop_verts] * scale
    uv = np.where(dominant[:, None] == 0, p[:, [1, 2]], np.where(dominant[:, None] == 1, p[:, [0, 2]], p[:, [0, 1]]))
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv.ravel())


def link(obj, collection):
    collection.objects.link(obj)
    return obj


def new_collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def bm_to_mesh(bm, name, material, uv_scale=1.0, smooth=True):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)
    if smooth:
        mesh.shade_smooth()
    axis_uvs(mesh, uv_scale)
    return mesh


def add_blob(bm, squash, subdivisions, amount, frequency, seed, offset=(0, 0, 0)):
    """A lumpy ellipsoid (canopies, shrubs, rocks): a unit icosphere displaced along its normals by noise,
    scaled by `squash` and moved by `offset`."""
    verts = bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=1.0)["verts"]
    unit = np.array([v.co for v in verts])  # on the unit sphere: its own normal
    n = fbm(unit[:, 0] * frequency + unit[:, 2] * 0.7 * frequency + seed * 0.37,
            unit[:, 1] * frequency - unit[:, 2] * 0.3 * frequency, 4, seed)
    co = unit * (1.0 + amount * n[:, None]) * np.asarray(squash) + np.asarray(offset)
    for v, p in zip(verts, co):
        v.co = p
    return bm


def cylinder(bm, radius_bottom, radius_top, depth, segments, matrix=Matrix()):
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius_bottom,
                          radius2=radius_top, depth=depth, matrix=matrix)


# --- Terrain ----------------------------------------------------------------------------------------------
def build_terrain(collection, mats):
    n = int(WIDTH / SPACING) + 1
    xs = np.linspace(-WIDTH / 2, WIDTH / 2, n)
    ys = np.linspace(-900.0, WIDTH - 900.0, n)
    gx, gy = np.meshgrid(xs, ys)
    gz = height(gx, gy)
    verts = np.stack([gx, gy, gz], -1).reshape(-1, 3)
    i = np.arange(n - 1)
    a = (i[None, :] + i[:, None] * n).ravel()
    quads = np.stack([a, a + 1, a + n + 1, a + n], 1)
    # Leave out quads entirely under deep water.
    keep = gz.ravel()[quads].max(1) > -8.0
    quads = quads[keep]
    # Material by place and slope: sand on the beach west of the quay, rock on cliffs and steep slopes,
    # paving on the town's streets and square, ground elsewhere.
    centre = verts[quads].mean(1)
    e1 = verts[quads[:, 1]] - verts[quads[:, 0]]
    e2 = verts[quads[:, 3]] - verts[quads[:, 0]]
    normal = np.cross(e1, e2)
    steep = 1 - np.abs(normal[:, 2]) / np.linalg.norm(normal, axis=1)
    cx, cy, cz = centre[:, 0], centre[:, 1], centre[:, 2]
    d = inland(cx, cy)
    jitter = fbm(cx / 9.0, cy / 9.0, 2, 77)
    in_town = np.abs(cx) < TOWN_HALF_WIDTH
    street = np.zeros(len(quads), bool)
    for road in ROADS:
        street |= in_town & (np.abs(d - road) < 2.6)
    street |= in_town & (d < 13.0) & (d > 0.0)
    street |= (np.abs(cx) < 4.5) & (d > 0.0) & (d < CHURCH[1] - 25)  # the stair street up to the church
    street |= np.hypot(cx - CHURCH[0], cy - (shore_y(CHURCH[0]) + CHURCH[1])) < 30
    material = np.full(len(quads), mats.index("ground"))
    material[(cz < 2.2 + jitter) & ~in_town] = mats.index("sand")
    material[steep > 0.55 + 0.1 * jitter] = mats.index("rock")
    material[street] = mats.index("cobbles")
    mesh = bpy.data.meshes.new("Terrain")
    used = np.unique(quads)
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(len(used))
    mesh.vertices.add(len(used))
    mesh.vertices.foreach_set("co", verts[used].astype(np.float32).ravel())
    mesh.loops.add(len(quads) * 4)
    mesh.loops.foreach_set("vertex_index", remap[quads].ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(len(quads)) * 4)
    mesh.polygons.foreach_set("loop_total", np.full(len(quads), 4))
    mesh.polygons.foreach_set("material_index", material)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    mesh.update()
    for m in mats:
        mesh.materials.append(MATERIALS[m])
    uv = verts[quads.ravel()][:, :2]
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    link(bpy.data.objects.new("Terrain", mesh), collection)
    log(f"terrain: {len(quads) * 2:,} triangles")


def build_sea(collection):
    # Far enough that a camera a few hundred metres up sees the sea up to the horizon, not the sky model's
    # ground beyond its edge.
    s = 200000.0
    b = Builder()
    b.poly([Vector((-s, -s, 0)), Vector((s, -s, 0)), Vector((s, s, 0)), Vector((-s, s, 0))], MATERIALS["sea"])
    link(bpy.data.objects.new("Sea", b.mesh("Sea", [MATERIALS["sea"]])), collection)


# --- The town ----------------------------------------------------------------------------------------------
WALLS = [("white", srgb(0.95, 0.94, 0.90), 6), ("cream", srgb(0.95, 0.88, 0.72), 4), ("ochre", srgb(0.92, 0.70, 0.42), 3),
         ("salmon", srgb(0.93, 0.66, 0.55), 2), ("yellow", srgb(0.96, 0.85, 0.52), 2), ("blue", srgb(0.70, 0.80, 0.88), 1),
         ("rose", srgb(0.88, 0.58, 0.55), 1), ("sand", srgb(0.86, 0.78, 0.64), 2)]
SHUTTERS = [("green", srgb(0.22, 0.42, 0.30)), ("blue", srgb(0.22, 0.38, 0.58)), ("teal", srgb(0.20, 0.50, 0.52)),
            ("brown", srgb(0.42, 0.28, 0.18)), ("grey", srgb(0.55, 0.58, 0.60))]
ROOFS = [("red", srgb(0.92, 0.70, 0.62)), ("brown", srgb(0.72, 0.58, 0.52)), ("orange", srgb(1.0, 0.82, 0.66))]


FLOOR = 3.1  # storey height
FLOWERS = ["red", "pink", "magenta"]
REVEAL = 0.25  # depth of the windows' and doors' openings in the walls


class Inserts:
    """What fills the openings (harbor_detail's window and door inserts) and pots of plants: a mesh per variant,
    instanced by objects."""

    def __init__(self, collection):
        self.collection, self.meshes, self.count = collection, {}, 0

    def place(self, key, matrix):
        if key not in self.meshes:
            kind = key[0]
            if kind == "window":
                _, width, height_, panes, lit, shutter, state = key
                part = D.window_insert(width, height_, REVEAL, panes, "WindowLit" if lit else "WindowGlass",
                                       None if shutter is None else f"Shutters_{shutter}",
                                       {"folded": None, "ajar": 1.1, "closed": math.pi - 0.06}[state])
            elif kind == "door":
                part = D.door_insert(1.1, 2.3, REVEAL, f"Door_{key[1]}")
            else:
                part = D.pot_with_plant(len(self.meshes), None if key[1] is None else f"Flowers_{key[1]}")
            self.meshes[key] = part.mesh("_".join(str(k) for k in key), rename=PLACEHOLDERS)
        obj = bpy.data.objects.new(self.meshes[key].name, self.meshes[key])
        obj.matrix_world = matrix
        self.collection.objects.link(obj)
        self.count += 1


def house(part, inserts, rng, frame, w, depth, floors, drop, walls, roof, shutter, lit_share):
    """One house in its frame (front along x at y = 0 facing -y, ground floor at z = 0; the walls reach `drop`
    below, where the slope behind falls away): walls with real openings, their inserts, trims and a roof."""
    top = floors * FLOOR
    roof_kind = "flat" if rng.random() < 0.35 else "gable"
    balcony = floors > 1 and rng.random() < 0.5
    balcony_floor = int(rng.integers(1, floors)) if balcony else -1
    door_colour = str(rng.choice(["brown", "green", "blue", "teal", "red"]))
    # The walls' frames: x along the wall, its face at y = 0 facing -y (out of the house).
    sides = [
        (Matrix.Translation((-w / 2, 0, 0)), w),
        (Matrix.Translation((w / 2, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z"), depth),
        (Matrix.Translation((w / 2, depth, 0)) @ Matrix.Rotation(math.pi, 4, "Z"), w),
        (Matrix.Translation((-w / 2, depth, 0)) @ Matrix.Rotation(-math.pi / 2, 4, "Z"), depth),
    ]
    flowers = rng.random() < 0.45
    for s, (side, length) in enumerate(sides):
        openings, fills = [], []
        if s != 2:  # the back faces the slope: no windows
            count = max(1, int((length - 0.8) / 2.7))
            xs = [(i + 0.5) * length / count for i in range(count)]
            for f in range(floors):
                if s != 0 and f == 0:
                    continue  # the slope buries the sides' ground floors
                for i, x in enumerate(xs):
                    if s == 0 and f == 0 and i == count // 2:
                        openings.append((x - 0.55, x + 0.55, 0.0, 2.3))
                        fills.append((("door", door_colour), x, 0.0))
                    elif s == 0 and f == balcony_floor and i == count // 2:
                        openings.append((x - 0.55, x + 0.55, f * FLOOR + 0.05, f * FLOOR + 2.3))
                        fills.append((("window", 1.1, 2.25, (2, 4), bool(rng.random() < lit_share), shutter, "folded"),
                                      x, f * FLOOR + 0.05))
                    else:
                        z0 = f * FLOOR + (1.0 if f == 0 else 0.9)
                        openings.append((x - 0.48, x + 0.48, z0, z0 + 1.45))
                        state = str(rng.choice(["folded", "folded", "ajar", "closed"])) if shutter else "folded"
                        fills.append((("window", 0.96, 1.45, (2, 3), bool(rng.random() < lit_share), shutter, state),
                                      x, z0))
                        if flowers and f > 0 and rng.random() < 0.25:
                            for k in (-1, 1):
                                fills.append((("pot", FLOWERS[int(rng.integers(len(FLOWERS)))]), x + k * 0.25, z0))
        wall_part = D.Part()
        D.wall(wall_part, length, -drop, top, openings, walls, REVEAL)
        part.extend(wall_part, frame @ side)
        for key, x, z in fills:
            m = frame @ side @ Matrix.Translation((x, 0.0 if key[0] != "pot" else -0.05, z))
            inserts.place(key, m)

    trim, stone = "Trim", "Plinth"
    local = D.Part()
    # A plinth, string courses at the floors on some houses, corner quoins on others.
    local.box((-w / 2 - 0.04, -0.04, -drop), (w / 2 + 0.04, depth + 0.04, 0.45), stone, skip="zZ")
    if rng.random() < 0.5:
        for f in range(1, floors):
            z = f * FLOOR - 0.12
            local.box((-w / 2 - 0.04, -0.04, z), (w / 2 + 0.04, depth + 0.04, z + 0.14), trim)
    if rng.random() < 0.3:
        # Blocks round the front corners, long on the front and short on the side by turns.
        z = 0.45
        for k in range(64):
            if z + 0.4 > top - 0.35:
                break
            a, b = (0.6, 0.35) if k % 2 == 0 else (0.35, 0.6)
            local.box((-w / 2 - 0.03, -0.03, z), (-w / 2 + a, b, z + 0.4), stone)
            local.box((w / 2 - a, -0.03, z), (w / 2 + 0.03, b, z + 0.4), stone)
            z += 0.45
    # A drainpipe down a front corner.
    if rng.random() < 0.5:
        cx = w / 2 - 0.12 if rng.random() < 0.5 else -w / 2 + 0.12
        local.cylinder(0.05, 0.05, (cx, -0.1, -drop), (cx, -0.1, top - 0.1), 8, "Iron", caps=False)
    # The roof.
    if roof_kind == "gable":
        # A cornice of two steps under the eaves.
        local.box((-w / 2 - 0.07, -0.07, top - 0.32), (w / 2 + 0.07, depth + 0.07, top - 0.18), trim)
        local.box((-w / 2 - 0.13, -0.13, top - 0.18), (w / 2 + 0.13, depth + 0.13, top - 0.02), trim)
        rise = D.gable_roof(local, w, depth, top, math.radians(rng.uniform(18, 26)), 0.4, roof, walls, trim)
        if rng.random() < 0.55:
            cx = rng.uniform(-w / 3, w / 3)
            cy = depth * rng.choice([0.3, 0.7])
            z = top + rise * (1 - abs(cy - depth / 2) / (depth / 2 + 0.4)) - 0.3
            D.chimney(local, cx, cy, z, top + rise + 0.9, walls, stone)
    else:
        local.box((-w / 2, 0, top - 0.02), (w / 2, depth, top), "Terrace")
        for lo, hi in (((-w / 2, -0.05, top), (w / 2, 0.25, top + 0.85)), ((-w / 2, depth - 0.25, top), (w / 2, depth + 0.05, top + 0.85)),
                       ((-w / 2 - 0.05, 0, top), (-w / 2 + 0.25, depth, top + 0.85)), ((w / 2 - 0.25, 0, top), (w / 2 + 0.05, depth, top + 0.85))):
            local.box(lo, hi, walls, skip="z")
            local.box((lo[0] - 0.04, lo[1] - 0.04, top + 0.85), (hi[0] + 0.04, hi[1] + 0.04, top + 0.92), stone)
        r = rng.random()
        if r < 0.45:  # a stair house onto the terrace
            sx, sy = rng.uniform(-w / 4, w / 4), rng.uniform(depth * 0.45, depth * 0.7)
            local.box((sx - 1.3, sy - 1.1, top), (sx + 1.3, sy + 1.1, top + 2.4), walls, skip="z")
            local.box((sx - 1.4, sy - 1.2, top + 2.4), (sx + 1.4, sy + 1.2, top + 2.52), stone)
        elif r < 0.75:  # a water tank
            local.cylinder(0.55, 0.55, (w / 4, depth * 0.6, top), (w / 4, depth * 0.6, top + 1.1), 14, "Tank")
        if rng.random() < 0.4:  # an aerial
            ax, ay = -w / 4, depth * 0.5
            local.cylinder(0.02, 0.02, (ax, ay, top), (ax, ay, top + 2.6), 6, "Iron", caps=False)
            for k in range(4):
                z = top + 1.9 + k * 0.17
                local.box((ax - 0.5 + k * 0.08, ay - 0.01, z), (ax + 0.5 - k * 0.08, ay + 0.01, z + 0.02), "Iron")
        if rng.random() < 0.35:
            for k in range(int(rng.integers(2, 5))):
                m = frame @ Matrix.Translation((rng.uniform(-w / 2 + 0.6, w / 2 - 0.6), 0.5, top))
                inserts.place(("pot", FLOWERS[int(rng.integers(len(FLOWERS)))] if rng.random() < 0.7 else None), m)
    # A balcony before the tall window: a slab with a moulded edge, a railing, pots.
    if balcony:
        count = max(1, int((w - 0.8) / 2.7))
        x = (count // 2 + 0.5) * w / count - w / 2  # the front's middle window, as the walls place it
        z = balcony_floor * FLOOR
        local.box((x - 1.4, -1.0, z - 0.16), (x + 1.4, 0, z + 0.04), stone, skip="Y")
        local.box((x - 1.45, -1.05, z - 0.2), (x + 1.45, -0.95, z - 0.1), stone)
        for seg, m in ((2.8, Matrix.Translation((x - 1.4, -0.95, z + 0.04))),
                       (0.95, Matrix.Translation((x - 1.38, 0.0, z + 0.04)) @ Matrix.Rotation(-math.pi / 2, 4, "Z")),
                       (0.95, Matrix.Translation((x + 1.38, -0.95, z + 0.04)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))):
            local.extend(D.railing(seg), m)
        if flowers:
            for k in (-1, 1):
                inserts.place(("pot", FLOWERS[int(rng.integers(len(FLOWERS)))]),
                              frame @ Matrix.Translation((x + k * 1.05, -0.6, z + 0.04)))
    part.extend(local, frame)


def build_town(collection, rng):
    """Houses on Poisson-spaced lots between the streets, facing down the slope towards the bay."""
    lots = []
    occupied = []  # x, y, radius
    cells = {}  # 16 m cells -> the lots in them
    church_y = float(shore_y(CHURCH[0]) + CHURCH[1])
    for attempt in range(60000):
        x = rng.uniform(-TOWN_HALF_WIDTH + 8, TOWN_HALF_WIDTH - 8)
        d = rng.uniform(20.0, 300.0)
        if any(abs(d - r) < 9.5 for r in ROADS) or abs(x) < 12 and d < 140:  # streets, the stair street
            continue
        y = float(shore_y(x)) + d
        if math.hypot(x - CHURCH[0], y - church_y) < 52:
            continue
        w, depth = rng.uniform(6.5, 12.0), rng.uniform(6.5, 10.0)
        radius = 0.5 * math.hypot(w, depth) + 0.8
        cx, cy = int(x // 16), int(y // 16)
        near = [lot for i in (-1, 0, 1) for j in (-1, 0, 1) for lot in cells.get((cx + i, cy + j), ())]
        if any((x - ox) ** 2 + (y - oy) ** 2 < (radius + orad) ** 2 for ox, oy, orad in near):
            continue
        occupied.append((x, y, radius))
        cells.setdefault((cx, cy), []).append((x, y, radius))
        lots.append((x, y, w, depth))
        if len(lots) >= 720:
            break
    log(f"town: {len(lots)} lots")
    inserts = Inserts(new_collection("Openings"))
    parts = {}
    walls_weights = np.array([wgt for _, _, wgt in WALLS], float)
    for x, y, w, depth in lots:
        part = parts.setdefault(int((x + TOWN_HALF_WIDTH) // 140), D.Part())
        # The front (local -y) faces (fx, fy): a turn of yaw about z takes (0, -1) to (sin yaw, -cos yaw).
        # Facing down the slope towards the bay's centre far out at sea, the town forms an amphitheatre.
        fx, fy = 0.25 * x - x, -700.0 - y
        yaw = math.atan2(fx, -fy) + rng.normal(0, 0.05)
        turn = Matrix.Rotation(yaw, 4, "Z")
        corners = [turn @ Vector(c) for c in ((-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, depth, 0), (-w / 2, depth, 0))]
        ground = height(np.array([x + c.x for c in corners]), np.array([y + c.y for c in corners]))
        floor = float(max(ground[0], ground[1]))  # the front's ground
        drop = floor - float(ground.min()) + 0.6
        frame = Matrix.Translation((x, y, floor)) @ turn
        floors = int(rng.choice([2, 3, 3, 4, 4, 5] if inland(x, y) < 120 else [1, 2, 2, 3, 3, 4]))
        walls = MATERIALS["walls_" + WALLS[rng.choice(len(WALLS), p=walls_weights / walls_weights.sum())][0]].name
        roof = MATERIALS["roof_" + ROOFS[rng.integers(len(ROOFS))][0]].name
        shutter = SHUTTERS[rng.integers(len(SHUTTERS))][0] if rng.random() < 0.75 else None
        house(part, inserts, rng, frame, w, depth, floors, drop, walls, roof, shutter, 0.28)
    triangles = 0
    for district, part in sorted(parts.items()):
        mesh = part.mesh(f"Houses{district}", rename=PLACEHOLDERS)
        triangles += sum(len(p.vertices) - 2 for p in mesh.polygons)
        link(bpy.data.objects.new(f"Houses{district}", mesh), collection)
    log(f"town: {triangles:,} triangles of walls and roofs, {inserts.count} inserts of {len(inserts.meshes)} kinds")
    return occupied


def build_church(collection):
    b = Builder()
    cx = CHURCH[0]
    cy = float(shore_y(cx) + CHURCH[1])
    z = float(height(cx, cy))
    stone, roof = MATERIALS["ashlar"], MATERIALS["roof_red"]
    f = Matrix.Translation((cx, cy, z))
    w, length, h = 14.0, 32.0, 15.0
    b.box((-w / 2, 0, -3), (w / 2, length, h), stone, f, skip="zZ")
    rise = 5.5
    p = [f @ Vector(v) for v in ((-w / 2 - 0.4, -0.4, h), (w / 2 + 0.4, -0.4, h), (w / 2 + 0.4, length + 0.4, h),
                                 (-w / 2 - 0.4, length + 0.4, h), (0, -0.4, h + rise), (0, length + 0.4, h + rise))]
    b.poly([p[0], p[4], p[5], p[3]], roof)
    b.poly([p[1], p[2], p[5], p[4]], roof)
    for y in (0.0, length):
        g = [f @ Vector(v) for v in ((-w / 2, y, h), (w / 2, y, h), (0, y, h + rise))]
        b.poly(g if y == 0 else g[::-1], stone)
    # The facade: steps, a door, a rose window and a pediment's cornice.
    b.box((-5, -3.0, -1), (5, 0, 0.35), stone, f)
    b.box((-5.5, -2.0, -1), (5.5, 0, 0.7), stone, f)
    b.box((-1.6, -0.08, 0.7), (1.6, 0, 5.5), MATERIALS["door"], f)
    disc = bmesh.new()
    bmesh.ops.create_circle(disc, cap_ends=True, segments=32, radius=2.2)
    for v in disc.verts:
        b.verts.append(f @ Vector((v.co.x, -0.05, 10.0 + v.co.y)))
    b.faces.append(tuple(range(len(b.verts) - len(disc.verts), len(b.verts))))
    b.mats.append(MATERIALS["glass"])
    disc.free()
    b.box((-w / 2 - 0.3, -0.3, h - 0.4), (w / 2 + 0.3, 0.2, h), stone, f)
    # The bell tower beside the facade, with its openings and a pyramid roof.
    t = Matrix.Translation((cx + w / 2 + 3.5, cy + 4.0, z))
    b.box((-3, -3, -3), (3, 3, 30), stone, t, skip="zZ")
    for k in range(4):
        side = t @ Matrix.Rotation(k * math.pi / 2, 4, "Z")
        b.poly([side @ Vector(v) for v in ((-1.2, -3.02, 23), (1.2, -3.02, 23), (1.2, -3.02, 27.5), (-1.2, -3.02, 27.5))],
               MATERIALS["opening"])
    b.box((-3.3, -3.3, 30), (3.3, 3.3, 30.6), stone, t)
    apex = t @ Vector((0, 0, 37))
    ring = [t @ Vector(v) for v in ((-3.2, -3.2, 30.6), (3.2, -3.2, 30.6), (3.2, 3.2, 30.6), (-3.2, 3.2, 30.6))]
    for i in range(4):
        b.poly([ring[i], ring[(i + 1) % 4], apex], roof)
    # The dome over the crossing: a drum and a half sphere with a lantern.
    mesh = b.mesh("Church", [stone, roof, MATERIALS["door"], MATERIALS["glass"], MATERIALS["opening"]])
    link(bpy.data.objects.new("Church", mesh), collection)
    bm = bmesh.new()
    cylinder(bm, 6.5, 6.5, 8.0, 32, Matrix.Translation((0, 0, 4.0)))
    link(bpy.data.objects.new("ChurchDrum", bm_to_mesh(bm, "ChurchDrum", stone, smooth=False)), collection).location = (
        cx, cy + 20, z + h)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=6.6)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -0.01], context="VERTS")
    cylinder(bm, 0.9, 0.9, 3.0, 12, Matrix.Translation((0, 0, 7.6)))
    link(bpy.data.objects.new("ChurchDome", bm_to_mesh(bm, "ChurchDome", MATERIALS["dome"], 0.5)), collection).location = (
        cx, cy + 20, z + h + 8)


def build_quay(collection):
    """The quay's wall along the town's shore, its parapet, and two piers."""
    b = Builder()
    stone = MATERIALS["ashlar"]
    xs = np.arange(-TOWN_HALF_WIDTH, TOWN_HALF_WIDTH + 0.1, 4.0)
    ys = shore_y(xs) - QUAY_OUT
    up, low, top = Vector((0, 0, 1)), Vector((0, 0, -4)), Vector((0, 0, QUAY + 0.03))
    for i in range(len(xs) - 1):
        a, c = Vector((xs[i], ys[i], 0)), Vector((xs[i + 1], ys[i + 1], 0))
        inward = up.cross(c - a).normalized() * (QUAY_OUT + SPACING + 0.6)  # over the terrain's edge behind it
        b.poly([a + low, c + low, c + top, a + top], stone)  # faces the sea
        b.poly([a + top, c + top, c + inward + top, a + inward + top], stone)
    for px in (-120.0, 95.0):
        py = float(shore_y(px))
        f = Matrix.Translation((px, py, 0))
        b.box((-3, -70, -3), (3, -QUAY_OUT + 0.5, QUAY), stone, f, skip="z")
        b.box((-2.4, -70, QUAY), (-2.1, 0, QUAY + 0.9), stone, f, skip="z")
    mesh = b.mesh("Quay", [stone])
    link(bpy.data.objects.new("Quay", mesh), collection)


# --- Instanced things -----------------------------------------------------------------------------------------
def prototypes():
    """Meshes the scene instances: trees, shrubs, rocks, lamps and boats."""
    p = {}
    # Trees of branches carrying cut-out leaf cards (harbor_detail.tree), three of each kind.
    leaves = {"cypress": "Leaves_scales", "pine": "Leaves_needles", "olive": "Leaves_olive", "shrub": "Leaves_broad"}
    for kind, card in leaves.items():
        for k in range(3):
            part = D.tree(kind, 100 * len(p) + k)
            p[f"{kind}{k}"] = part.mesh(f"{kind.title()}{k}", rename={"BARK": "Bark", "LEAVES": card})
    for k in range(4):
        p[f"rock{k}"] = bm_to_mesh(add_blob(bmesh.new(), (1.0, 0.8, 0.6), 2, 0.35, 0.9, 700 + k), f"Rock{k}", MATERIALS["rock"], 0.4,
                                   smooth=False)
    # A lamp post: an iron post and arm, and a glowing globe.
    bm = bmesh.new()
    cylinder(bm, 0.09, 0.06, 4.2, 8, Matrix.Translation((0, 0, 2.1)))
    cylinder(bm, 0.03, 0.03, 0.8, 6, Matrix.Translation((0.4, 0, 4.1)) @ Matrix.Rotation(math.pi / 2, 4, "Y"))
    p["lamp_post"] = bm_to_mesh(bm, "LampPost", MATERIALS["iron"], 1.0, smooth=False)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.2, matrix=Matrix.Translation((0.8, 0, 3.85)))
    p["lamp_globe"] = bm_to_mesh(bm, "LampGlobe", MATERIALS["lamp"], 1.0)
    # Boats: a hull lofted through U-shaped sections, a cabin, a deck; colours vary by mesh.
    for k, (length, beam, colour) in enumerate([(6.5, 2.3, "white"), (5.0, 1.9, "blue"), (8.0, 2.7, "red"),
                                                (6.0, 2.1, "yellow"), (4.2, 1.6, "green")]):
        bm = bmesh.new()
        rings = []
        for i in range(13):
            t = i / 12.0
            y = (t - 0.5) * length
            half = beam / 2 * (math.sin(math.pi * min(1.0, t * 1.15)) ** 0.6) if t < 0.98 else 0.02
            half = max(half, 0.05)
            ring = []
            for j in range(9):
                a = math.pi * j / 8.0
                ring.append(bm.verts.new((half * -math.cos(a), y, 1.0 - 0.9 * math.sin(a) * (0.6 + 0.4 * half / (beam / 2)) - 0.25 * t * t)))
            rings.append(ring)
        for i in range(12):
            for j in range(8):
                bm.faces.new((rings[i][j], rings[i][j + 1], rings[i + 1][j + 1], rings[i + 1][j]))
        hull = bm_to_mesh(bm, f"Hull{k}", MATERIALS[f"hull_{colour}"], 1.0)
        b = Builder()
        deck = MATERIALS["deck"]
        b.box((-beam / 2 + 0.15, -length / 2 + 0.3, 0.75), (beam / 2 - 0.15, length / 2 - 0.6, 0.85), deck)
        b.box((-beam / 3, -length / 2 + 0.6, 0.85), (beam / 3, -length / 2 + 0.6 + length * 0.3, 2.0), MATERIALS["walls_white"])
        b.box((-beam / 3 - 0.05, -length / 2 + 0.55, 2.0), (beam / 3 + 0.05, -length / 2 + 0.65 + length * 0.3, 2.1), deck)
        p[f"boat{k}"] = (hull, b.mesh(f"Cabin{k}", [deck, MATERIALS["walls_white"]]))
    return p


def place(collection, mesh, location, yaw=0.0, scale=1.0, name=None):
    obj = bpy.data.objects.new(name or mesh.name, mesh)
    obj.location = location
    obj.rotation_euler = (0.0, 0.0, yaw)
    obj.scale = (scale, scale, scale)
    collection.objects.link(obj)
    return obj


def scatter(rng, count, region, accept):
    """`count` random points of `region` (x0, x1, y0, y1) that `accept(x, y, z, d, steep)` keeps."""
    x0, x1, y0, y1 = region
    x = rng.uniform(x0, x1, count)
    y = rng.uniform(y0, y1, count)
    z = height(x, y)
    gx = (height(x + 1.5, y) - height(x - 1.5, y)) / 3.0
    gy = (height(x, y + 1.5) - height(x, y - 1.5)) / 3.0
    steep = np.hypot(gx, gy)
    keep = accept(x, y, z, inland(x, y), steep)
    return x[keep], y[keep], z[keep]


def away_from(x, y, occupied, margin):
    if not occupied:
        return np.ones(len(x), bool)
    o = np.asarray(occupied)
    ok = np.ones(len(x), bool)
    for start in range(0, len(x), 2000):
        dx = x[start:start + 2000, None] - o[None, :, 0]
        dy = y[start:start + 2000, None] - o[None, :, 1]
        ok[start:start + 2000] = (np.hypot(dx, dy) > o[None, :, 2] + margin).all(1)
    return ok


def build_nature(collection, protos, rng, occupied):
    church_y = float(shore_y(CHURCH[0]) + CHURCH[1])
    streets = lambda x, d: np.min([np.abs(d - r) for r in ROADS], axis=0) > 4.5  # noqa: E731
    counts = {}

    def put(kind, xs, ys, zs, scale_range, sink=0.2):
        for x, y, z in zip(xs, ys, zs):
            k = int(rng.integers(3))
            yaw = float(rng.uniform(0, 2 * math.pi))
            s = float(rng.uniform(*scale_range))
            proto = protos[f"{kind}{k}"]
            for mesh in proto if isinstance(proto, tuple) else (proto,):
                place(collection, mesh, (x, y, z - sink), yaw, s)
        counts[kind] = counts.get(kind, 0) + len(xs)

    # Cypresses in the town's gardens and along the street to the church.
    x, y, z = scatter(rng, 9000, (-TOWN_HALF_WIDTH, TOWN_HALF_WIDTH, -250, 700),
                      lambda x, y, z, d, s: (d > 18) & (d < 320) & streets(x, d) & (s < 0.6))
    keep = away_from(x, y, occupied, 1.2) & (np.hypot(x - CHURCH[0], y - church_y) > 40)
    put("cypress", x[keep][:420], y[keep][:420], z[keep][:420], (0.8, 1.35))
    ys = shore_y(0) + np.arange(20, 140, 9.0)
    put("cypress", np.concatenate([np.full(len(ys), -7.5), np.full(len(ys), 7.5)]), np.concatenate([ys, ys]),
        height(np.concatenate([np.full(len(ys), -7.5), np.full(len(ys), 7.5)]), np.concatenate([ys, ys])), (1.0, 1.1))
    # Olive terraces above the town, umbrella pines on the headlands and the hills, scrub everywhere wild.
    x, y, z = scatter(rng, 80000, (-700, 700, -200, 1000),
                      lambda x, y, z, d, s: (d > 300) & (d < 640) & (s < 0.6) & (np.abs(x) < 650))
    put("olive", x[:3500], y[:3500], z[:3500], (0.8, 1.2))
    x, y, z = scatter(rng, 250000, (-1600, 1600, -500, 2400),
                      lambda x, y, z, d, s: (z > 4) & (s < 0.8) & ((np.abs(x) > TOWN_HALF_WIDTH + 30) | (d > 330)) &
                      (fbm(x / 300.0, y / 300.0, 3, 91) > -0.12))
    put("pine", x[:11000], y[:11000], z[:11000], (0.7, 1.3), sink=0.5)
    x, y, z = scatter(rng, 200000, (-1600, 1600, -500, 2400),
                      lambda x, y, z, d, s: (z > 1.5) & (s < 1.1) & ((np.abs(x) > TOWN_HALF_WIDTH + 10) | (d > 310)))
    put("shrub", x[:8000], y[:8000], z[:8000], (0.6, 1.8), sink=0.3)
    x, y, z = scatter(rng, 40000, (-1500, 1500, -500, 1400),
                      lambda x, y, z, d, s: (z > -1) & (s > 0.6) & ((np.abs(x) > TOWN_HALF_WIDTH + 10) | (d > 330)))
    put("rock", x[:900], y[:900], z[:900], (1.0, 4.0), sink=0.8)
    log("nature: " + ", ".join(f"{n} {k}" for k, n in counts.items()))


def build_harbour_things(collection, protos, rng):
    # Lamps along the promenade and the streets.
    def inland_yaw(x):  # turns the lamp's arm (local +x) up the slope, away from the shore
        slope = float(shore_y(x + 1) - shore_y(x - 1)) / 2
        return math.atan2(1.0, -slope)

    lamps = 0
    for x in np.arange(-TOWN_HALF_WIDTH + 6, TOWN_HALF_WIDTH - 5, 16.0):
        for mesh in (protos["lamp_post"], protos["lamp_globe"]):
            place(collection, mesh, (x, float(shore_y(x)) - QUAY_OUT + 1.0, QUAY), inland_yaw(x))
        lamps += 1
    for road in ROADS:
        for x in np.arange(-TOWN_HALF_WIDTH + 12, TOWN_HALF_WIDTH - 10, 26.0):
            y = float(shore_y(x)) + road - 2.8
            for mesh in (protos["lamp_post"], protos["lamp_globe"]):
                place(collection, mesh, (x, y, float(height(x, y))), inland_yaw(x))
            lamps += 1
    # Boats moored along the quay and the piers, a few more out in the bay.
    boats = 0
    for x in np.arange(-TOWN_HALF_WIDTH + 25, TOWN_HALF_WIDTH - 25, 9.5):
        if rng.random() < 0.3:
            continue
        y = float(shore_y(x)) - QUAY_OUT - rng.uniform(2.0, 4.5)
        k = int(rng.integers(5))
        for mesh in protos[f"boat{k}"]:
            place(collection, mesh, (x, y, -0.55), math.pi / 2 + rng.normal(0, 0.06))
        boats += 1
    for px in (-120.0, 95.0):
        py = float(shore_y(px))
        for side in (-1, 1):
            for t in np.arange(-62, -6, 7.5):
                if rng.random() < 0.25:
                    continue
                k = int(rng.integers(5))
                for mesh in protos[f"boat{k}"]:
                    place(collection, mesh, (px + side * rng.uniform(4.6, 5.6), py + t, -0.55), rng.normal(0, 0.05))
                boats += 1
    for _ in range(14):
        x, y = rng.uniform(-300, 300), rng.uniform(-230, -60)
        if y > float(shore_y(x)) - 40:
            continue
        k = int(rng.integers(5))
        for mesh in protos[f"boat{k}"]:
            place(collection, mesh, (x, y, -0.55), rng.uniform(0, 2 * math.pi))
        boats += 1
    # A breakwater of boulders from the east headland, with a beacon at its end.
    path = [Vector((560 - 330 * t, -250 + 70 * t - 40 * t * t, 0)) for t in np.linspace(0, 1, 120)]
    for p in path:
        for _ in range(3):
            k = int(rng.integers(4))
            place(collection, protos[f"rock{k}"], p + Vector((rng.normal(0, 3), rng.normal(0, 3), rng.uniform(-1.5, 0.8))),
                  rng.uniform(0, 6.28), float(rng.uniform(2.2, 3.6)))
    tip = path[-1]
    beacon = bmesh.new()
    cylinder(beacon, 1.2, 1.0, 6.0, 16, Matrix.Translation((0, 0, 3.0)))
    link(bpy.data.objects.new("Beacon", bm_to_mesh(beacon, "Beacon", MATERIALS["walls_white"], smooth=False)), collection).location = tip
    light = bmesh.new()
    bmesh.ops.create_uvsphere(light, u_segments=12, v_segments=8, radius=0.45, matrix=Matrix.Translation((0, 0, 6.5)))
    link(bpy.data.objects.new("BeaconLight", bm_to_mesh(light, "BeaconLight", MATERIALS["beacon"])), collection).location = tip
    log(f"harbour: {lamps} lamps, {boats} boats, {len(path) * 3} breakwater boulders")


def build_landmarks(collection):
    # The lighthouse on the east headland's cliff.
    x, y = 585.0, float(shore_y(585.0)) + 16.0
    z = float(height(x, y))
    bm = bmesh.new()
    cylinder(bm, 3.4, 2.4, 20.0, 32, Matrix.Translation((0, 0, 10.0)))
    cylinder(bm, 3.6, 3.6, 0.5, 32, Matrix.Translation((0, 0, 20.25)))
    link(bpy.data.objects.new("Lighthouse", bm_to_mesh(bm, "Lighthouse", MATERIALS["walls_white"], smooth=True)), collection).location = (x, y, z - 1)
    bm = bmesh.new()
    cylinder(bm, 1.6, 1.6, 2.6, 24, Matrix.Translation((0, 0, 21.8)))
    link(bpy.data.objects.new("LighthouseLantern", bm_to_mesh(bm, "LighthouseLantern", MATERIALS["lantern"])), collection).location = (x, y, z - 1)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=2.0, radius2=0.1, depth=2.0, matrix=Matrix.Translation((0, 0, 24.1)))
    link(bpy.data.objects.new("LighthouseRoof", bm_to_mesh(bm, "LighthouseRoof", MATERIALS["hull_red"])), collection).location = (x, y, z - 1)
    house = Builder()
    house.box((-5, -3, -2), (5, 3, 4), MATERIALS["walls_white"], Matrix.Translation((x - 9, y + 2, z)))
    link(bpy.data.objects.new("KeeperHouse", house.mesh("KeeperHouse", [MATERIALS["walls_white"]])), collection)
    # The fort on the west headland: a round tower and curtain walls with crenellations.
    fx, fy = -560.0, float(shore_y(-560.0)) + 26.0
    fz = float(height(fx, fy))
    b = Builder()
    stone = MATERIALS["ashlar"]
    for i in range(4):
        a = i * math.pi / 2 + 0.3
        c = (i + 1) * math.pi / 2 + 0.3
        p0 = Vector((fx + 22 * math.cos(a), fy + 22 * math.sin(a), 0))
        p1 = Vector((fx + 22 * math.cos(c), fy + 22 * math.sin(c), 0))
        along = (p1 - p0).normalized()
        frame = Matrix.Translation((p0.x, p0.y, fz)) @ Matrix.Rotation(math.atan2(along.y, along.x), 4, "Z")
        length = (p1 - p0).length
        b.box((0, -1.2, -8), (length, 1.2, 9), stone, frame)
        for k in range(int(length / 2.4)):
            b.box((k * 2.4, -1.2, 9), (k * 2.4 + 1.2, 1.2, 10.2), stone, frame, skip="z")
    link(bpy.data.objects.new("FortWalls", b.mesh("FortWalls", [stone])), collection)
    bm = bmesh.new()
    cylinder(bm, 8.0, 7.2, 24.0, 40, Matrix.Translation((0, 0, 6.0)))
    link(bpy.data.objects.new("FortTower", bm_to_mesh(bm, "FortTower", stone, 0.25, smooth=True)), collection).location = (fx, fy, fz)


# --- Scene ---------------------------------------------------------------------------------------------------
MATERIALS = {}
# harbor_detail's placeholder materials -> the scene's.
PLACEHOLDERS = {"TRIM": "Trim", "SILL": "Sill", "IRON": "Iron", "POT": "Terracotta", "PLANT": "Scrub"}


def make_materials():
    M = MATERIALS
    for name, colour, _ in WALLS:
        M[f"walls_{name}"] = make_material(f"Plaster_{name}", colour, "plaster", 2.5)
    for name, colour in SHUTTERS:
        M[f"shutters_{name}"] = make_material(f"Shutters_{name}", colour, "painted", 1.2)
    for name, colour in ROOFS:
        M[f"roof_{name}"] = make_material(f"RoofTiles_{name}", colour, "roof_tiles", 3.0)
    M["trim"] = make_material("Trim", srgb(0.92, 0.91, 0.87), "plaster", 1.5)
    M["plinth"] = make_material("Plinth", srgb(0.78, 0.75, 0.68), "ashlar", 2.0)
    M["sill"] = make_material("Sill", srgb(0.85, 0.83, 0.78), roughness=0.6)
    M["glass"] = make_material("WindowGlass", srgb(0.10, 0.12, 0.13), roughness=0.06, metallic=0.0)
    M["window_lit"] = make_material("WindowLit", srgb(0.10, 0.08, 0.06), roughness=0.08, nits=1800.0,
                                    emission=(1.0, 0.62, 0.30))
    M["opening"] = make_material("DarkOpening", (0.01, 0.01, 0.01), roughness=1.0)
    M["door"] = make_material("Door", srgb(0.55, 0.38, 0.26), "planks", 1.0)
    M["iron"] = make_material("Iron", srgb(0.14, 0.14, 0.14), roughness=0.45, metallic=1.0)
    M["ashlar"] = make_material("Limestone", srgb(1.0, 1.0, 1.0), "ashlar", 3.0)
    M["dome"] = make_material("DomeTiles", srgb(0.62, 0.78, 0.74), "roof_tiles", 2.0)
    M["ground"] = make_material("Ground", srgb(0.92, 1.0, 0.82), "ground", 4.0)
    M["sand"] = make_material("Sand", srgb(1.0, 1.0, 1.0), "sand", 3.0)
    M["rock"] = make_material("Rock", srgb(1.0, 1.0, 1.0), "rock", 6.0)
    M["cobbles"] = make_material("Cobbles", srgb(1.0, 1.0, 1.0), "cobbles", 3.0)
    M["sea"] = make_material("Sea", srgb(0.06, 0.16, 0.19), "water", 9.0)
    M["sea"].node_tree.nodes["Normal Map"].inputs["Strength"].default_value = 2.5
    M["sea"].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.05
    for link_ in list(M["sea"].node_tree.links):  # calm water: the texture's normals, a constant roughness
        if link_.to_socket.name == "Roughness":
            M["sea"].node_tree.links.remove(link_)
    M["shrub"] = make_material("Scrub", srgb(0.50, 0.54, 0.36), "foliage", 1.0)
    M["bark"] = make_material("Bark", srgb(0.9, 0.85, 0.8), "bark", 1.5)
    M["lamp"] = make_material("LampGlobe", (0.9, 0.85, 0.75), roughness=0.3, nits=40000.0, emission=(1.0, 0.72, 0.42))
    M["lantern"] = make_material("LighthouseLantern", (0.9, 0.9, 0.9), roughness=0.2, nits=250000.0,
                                 emission=(1.0, 0.93, 0.80))
    M["beacon"] = make_material("Beacon", (0.6, 0.1, 0.1), roughness=0.3, nits=60000.0, emission=(1.0, 0.15, 0.08))
    M["deck"] = make_material("Deck", srgb(0.75, 0.68, 0.58), "planks", 1.2)
    for name, colour in (("brown", srgb(0.45, 0.30, 0.20)), ("green", srgb(0.20, 0.36, 0.26)),
                         ("blue", srgb(0.20, 0.32, 0.50)), ("teal", srgb(0.18, 0.42, 0.44)), ("red", srgb(0.50, 0.14, 0.10))):
        M[f"door_{name}"] = make_material(f"Door_{name}", colour, "painted", 1.0)
    for name, colour in (("red", srgb(0.80, 0.08, 0.08)), ("pink", srgb(0.92, 0.40, 0.58)),
                         ("magenta", srgb(0.72, 0.12, 0.52))):
        M[f"flowers_{name}"] = make_material(f"Flowers_{name}", colour, roughness=0.55)
    M["terracotta"] = make_material("Terracotta", srgb(0.74, 0.40, 0.26), "plaster", 1.0)
    M["terrace"] = make_material("Terrace", srgb(0.82, 0.62, 0.48), "cobbles", 1.5)
    M["tank"] = make_material("Tank", srgb(0.80, 0.80, 0.78), roughness=0.35, metallic=0.6)
    for kind, colour in (("broad", srgb(1.0, 1.0, 1.0)), ("olive", srgb(1.0, 1.0, 1.0)), ("needles", srgb(1.0, 1.0, 1.0)),
                         ("scales", srgb(1.0, 1.0, 1.0))):
        M[f"leaves_{kind}"] = make_material(f"Leaves_{kind}", colour, f"leaves_{kind}", 1.0, cutout=True)
    for name, colour in (("white", srgb(0.92, 0.92, 0.90)), ("blue", srgb(0.15, 0.32, 0.62)), ("red", srgb(0.70, 0.12, 0.10)),
                         ("yellow", srgb(0.92, 0.72, 0.18)), ("green", srgb(0.15, 0.45, 0.32))):
        M[f"hull_{name}"] = make_material(f"Hull_{name}", colour, "painted", 1.5)


def setup_view(scene):
    # The sun low in the west-south-west, the lamps and windows already lit.
    elevation, azimuth = math.radians(7.5), math.radians(248.0)  # azimuth from north (+y) towards east (+x)
    towards = Vector((math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation)))
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 4.0
    sun.angle = math.radians(0.53)
    sun_object = bpy.data.objects.new("Sun", sun)
    sun_object.rotation_euler = (-towards).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun_object)
    world = bpy.data.worlds.new("Dusk")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.25, 0.32, 0.45, 1.0)
    scene.world = world

    def camera(name, eye, target, lens):
        data = bpy.data.cameras.new(name)
        data.lens = lens
        data.clip_end = 20000.0
        obj = bpy.data.objects.new(name, data)
        obj.location = eye
        obj.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(obj)
        return obj

    scene.camera = camera("Harbour", (-170.0, -400.0, 30.0), (30.0, 160.0, 62.0), 28.0)
    camera("Promenade", (-60.0, float(shore_y(-60.0)) + 4.0, QUAY + 1.7), (60.0, float(shore_y(60.0)) + 8.0, 6.0), 24.0)
    camera("Overview", (-900.0, -1250.0, 420.0), (40.0, 150.0, 30.0), 35.0)
    stair = float(shore_y(0.0)) + 62.0  # on the stair street, looking up it at the church
    church = float(shore_y(0.0)) + CHURCH[1]
    camera("ChurchView", (0.0, stair, float(height(0.0, stair)) + 1.7), (0.0, church, float(height(0.0, church)) + 11.0),
           24.0)
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    s = scene.airender
    s.ev100 = 12.0
    s.aerosol_depth = 0.09
    s.clouds = True
    s.cloud_coverage = 0.3
    s.cloud_bottom = 1900.0
    s.cloud_top = 3600.0


def setup_ui():
    """The .blend opens looking through the scene's camera with textures shown, and the properties at the
    render tab, where the add-on's panel is."""
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.clip_end = 30000.0
                    space.shading.color_type = "TEXTURE"
                    space.region_3d.view_perspective = "CAMERA"
                elif space.type == "PROPERTIES":
                    space.context = "RENDER"


def main():
    import addon_utils

    addon_utils.enable("airender", default_set=True)
    import airender

    OUT.mkdir(parents=True, exist_ok=True)
    TEXTURE_DIR.mkdir(exist_ok=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for data in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for item in list(data):
            data.remove(item)
    scene = bpy.context.scene
    rng = np.random.default_rng(2026)
    make_materials()
    log("materials and textures")
    land = new_collection("Land")
    build_terrain(land, ["ground", "sand", "rock", "cobbles"])
    build_sea(land)
    town = new_collection("Town")
    occupied = build_town(town, rng)
    build_church(town)
    build_quay(town)
    build_landmarks(town)
    log("town")
    protos = prototypes()
    harbour = new_collection("Harbour")
    build_harbour_things(harbour, protos, rng)
    nature = new_collection("Nature")
    build_nature(nature, protos, rng, occupied)
    setup_view(scene)
    setup_ui()
    blend = OUT / "harbor.blend"
    bpy.context.preferences.filepaths.save_version = 0  # no harbor.blend1 beside it
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    bpy.ops.file.make_paths_relative()  # the textures beside it: the folder can move
    bpy.ops.wm.save_mainfile(compress=True)
    log(f"saved {blend} ({len(bpy.data.objects)} objects)")
    glb = airender.export_scene(OUT / "harbor.glb")
    log(f"exported {glb} ({glb.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
