"""Water lilies' templates made from photos (docs/architecture.md §8.22): pads, curled pads, flowers and buds in one
glTF file, which AddLilyPads (LilyPads.cpp) instances on Zorah's ponds. Blender's Python:

  blender --background --factory-startup --python build_lilies.py -- --photos DIR --output lilies.glb
          [--blend lilies.blend] [--preview preview.glb]

`python3 tools/air.py fetch-scenes lilies` runs it after downloading photos.json's photos into DIR. The pads'
textures and outlines are cut out of the photos (lilyphoto.make_pad), a petal's and a sepal's texture likewise
(make_petal); their shapes are modelled here. Deterministic: the same photos make the same file.

Every template is a mesh at the origin, named as LilyPads.cpp looks for it, glTF's +y up (Blender's +z):
  LilyPad_<pad>_<i>    a pad from photos.json (as many as its `variants`), flat but for a gentle wave of its rim and
                       swell of its blade: its veins' apex at the origin, its cleft along +x, its rim at most 1 from
                       the apex. Its upper side has the pad's material, its underside and the cut edge between them
                       (0.7% of its radius thick) LilyPadUnderside's.
  LilyPadCurled_<pad>  the same pad with a part of its rim turned up, showing the underside
  WaterLily_White_<i>  a flower whose outer petals are 1 long, its receptacle at the origin: four sepals, 29 petals
                       in four whorls, 64 stamens round the stigma's disc; open (0) and half open (1)
  WaterLily_Pink_<i>   the same with a pink water lily's petals
  LilyBud_Closed       a bud 1 tall along +y from the origin, its four sepals closed
  LilyBud_Opening      a bud whose sepals part near its top, where the petals' white shows
--preview writes them laid out on dark water under the sun, with a camera, for a look with
`aircli render --scene preview.glb`.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lilyphoto as lp  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
EXTENT = 1.03  # the pad textures' half width, in pad units
UNDERSIDE_SCALE = 0.9  # the underside's texture, shrunk: its own rim stays off the pads'
THICKNESS = 0.007  # pads', in pad units


# ------------------------------------------------------------------------------------------------
# Blender data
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
    """lilyphoto's normals (x right, y down the image) as a glTF normal map (green up)."""
    encoded = np.stack([0.5 + 0.5 * normal[..., 0], 0.5 - 0.5 * normal[..., 1], 0.5 + 0.5 * normal[..., 2]], axis=2)
    return make_image(name, encoded, colour=False)


def surface_image(name, roughness):
    """glTF's metallic-roughness texture: roughness in green, no metal in blue."""
    return make_image(name, np.stack([np.ones_like(roughness), roughness, np.zeros_like(roughness)], axis=2),
                      colour=False)


def make_material(name, albedo, normal=None, surface=None, normal_strength=1.0):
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
    if surface is not None:
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = surface
        split = nodes.new("ShaderNodeSeparateColor")
        links.new(texture.outputs["Color"], split.inputs["Color"])
        links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
        links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    if normal is not None:
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = normal
        bump = nodes.new("ShaderNodeNormalMap")
        bump.inputs["Strength"].default_value = normal_strength
        links.new(texture.outputs["Color"], bump.inputs["Color"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


class Geometry:
    """Triangles under construction: positions (Blender's axes), per-vertex UVs (Blender's: v up), and per triangle
    an index into the mesh's materials."""

    def __init__(self):
        self.positions, self.uvs, self.triangles, self.materials = [], [], [], []
        self.count = 0

    def add(self, positions, uvs, triangles, material):
        positions = np.asarray(positions, np.float64).reshape(-1, 3)
        self.positions.append(positions)
        self.uvs.append(np.asarray(uvs, np.float64).reshape(-1, 2))
        triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
        self.triangles.append(triangles + self.count)
        self.materials.append(np.full(len(triangles), material, np.int32))
        self.count += len(positions)

    def mesh(self, name, materials):
        positions = np.concatenate(self.positions).astype(np.float32)
        uvs = np.concatenate(self.uvs).astype(np.float32)
        triangles = np.concatenate(self.triangles).astype(np.int32)
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(positions))
        mesh.vertices.foreach_set("co", positions.ravel())
        mesh.loops.add(triangles.size)
        mesh.loops.foreach_set("vertex_index", triangles.ravel())
        mesh.polygons.add(len(triangles))
        mesh.polygons.foreach_set("loop_start", np.arange(0, triangles.size, 3, dtype=np.int32))
        mesh.polygons.foreach_set("material_index", np.concatenate(self.materials))
        mesh.update(calc_edges=True)
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uvs[triangles.ravel()].ravel())
        for material in materials:
            mesh.materials.append(material)
        mesh.shade_smooth()
        mesh.validate()
        return mesh


def grid_triangles(rows, columns, first=0):
    """Two triangles per cell of a rows x columns grid of vertices (row-major)."""
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij")
    a = first + r * columns + c
    b, d = a + 1, a + columns
    return np.concatenate([np.stack([a, d, b], -1).reshape(-1, 3), np.stack([b, d, d + 1], -1).reshape(-1, 3)])


def facing(positions, triangles, direction):
    """The triangles turned, where needed, so that their normals point along `direction` (one per triangle, or one
    for all)."""
    p = positions[triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    flip = np.einsum("ij,ij->i", n, np.broadcast_to(direction, n.shape)) < 0.0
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
# Pads
# ------------------------------------------------------------------------------------------------

RINGS = np.array([0.03, 0.08, 0.15, 0.24, 0.34, 0.45, 0.56, 0.66, 0.75, 0.83, 0.89, 0.94, 0.975, 1.0])
SPOKES = 160


def lamina_span(angles, radii):
    """The angles the leaf spans round its apex, from one side of the cleft to the other (a0 < a1 <= a0 + 2 pi). A
    closed cleft (the lobes overlap) keeps a sliver open at +x."""
    leaf = radii > 0.25
    n = len(angles)
    if leaf.all():
        return 0.012, 2.0 * math.pi - 0.012
    start = int(np.argmin(leaf))  # a spoke into the cleft
    rolled = np.roll(leaf, -start)
    best, i = (0, 0), 0
    while i < n:
        if rolled[i]:
            j = i
            while j < n and rolled[j]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    a0 = float(angles[(best[0] + start) % n])
    a1 = float(angles[(best[1] - 1 + start) % n])
    while a1 <= a0:
        a1 += 2.0 * math.pi
    return a0, a1


def rim_radius(angles, radii, at):
    """The outline's distance from the apex at angles `at`, smoothed over the leaf's own samples (a degree)."""
    leaf = (radii > 0.25).astype(np.float64)
    k = np.ones(3)
    wrap = lambda a: np.concatenate([a[-1:], a, a[:1]])
    sums = np.convolve(wrap(radii * leaf), k, "valid")
    weights = np.convolve(wrap(leaf), k, "valid")
    smooth = np.where(weights > 0, sums / np.maximum(weights, 1e-9), radii)
    period = 2.0 * math.pi
    return np.interp(np.mod(at + math.pi, period), np.mod(angles + math.pi, period), smooth, period=period)


def pad_heights(fx, fy, ring, angle, rng, curl):
    """A pad's surface above its flat outline (pad units) and how far each point is pulled towards the apex: a
    gentle wave of its rim and swell of its blade, and a rim turned up where `curl` says (amount, at, half width)."""
    lobes = int(rng.integers(3, 6))
    wave = rng.uniform(0.008, 0.016) * ring ** 3 * (0.5 + 0.5 * np.sin(lobes * angle + rng.uniform(0, 2 * math.pi)))
    swell = np.zeros_like(fx)
    for _ in range(3):
        k = rng.uniform(1.5, 3.5)
        heading = rng.uniform(0, 2 * math.pi)
        swell += 0.0035 * np.sin(k * (fx * math.cos(heading) + fy * math.sin(heading)) + rng.uniform(0, 2 * math.pi))
    height = wave + swell * np.minimum(ring / 0.3, 1.0)
    pull = np.ones_like(fx)
    if curl is not None:
        amount, at, half = curl
        d = np.abs(np.mod(angle - at + math.pi, 2 * math.pi) - math.pi)
        sector = lp.smoothstep(half, 0.5 * half, d) if half < math.pi else np.ones_like(d)
        lift = amount * sector * np.maximum(0.0, (ring - 0.62) / 0.38) ** 2.2
        height = height + lift
        radius = np.maximum(np.hypot(fx, fy), 1e-6)
        pull = np.maximum(radius - 0.45 * lift, 0.0) / radius
    return height, pull


def pad_geometry(pad, rng, curl=None):
    """A pad's upper side over a polar grid round its apex out to its outline, its underside THICKNESS beneath it
    and the cut edge between them."""
    a0, a1 = lamina_span(pad.angles, pad.radii)
    spokes = np.linspace(a0, a1, SPOKES)
    rim = rim_radius(pad.angles, pad.radii, spokes)
    ring = np.concatenate([[0.0], np.repeat(RINGS, SPOKES)])
    angle = np.concatenate([[0.5 * (a0 + a1)], np.tile(spokes, len(RINGS))])
    radius = ring * np.concatenate([[0.0], np.tile(rim, len(RINGS))])
    fx, fy = radius * np.cos(angle), radius * np.sin(angle)  # the canonical frame: y down the photo
    height, pull = pad_heights(fx, fy, ring, angle, rng, curl)
    top = np.stack([fx * pull, -fy * pull, height], axis=1)  # Blender: the photo's down is -y
    # The apex's fan, then the rings' quads.
    fan = np.stack([np.zeros(SPOKES - 1, np.int64), 1 + np.arange(SPOKES - 1), 2 + np.arange(SPOKES - 1)], axis=1)
    triangles = np.concatenate([fan, grid_triangles(len(RINGS), SPOKES, first=1)])
    triangles = facing(top, triangles, UP)
    normals = vertex_normals(top, triangles)
    bottom = top - normals * THICKNESS
    uv_top = np.stack([0.5 + fx / (2 * EXTENT), 0.5 - fy / (2 * EXTENT)], axis=1)
    uv_under = np.stack([0.5 + UNDERSIDE_SCALE * fx / (2 * EXTENT), 0.5 - UNDERSIDE_SCALE * fy / (2 * EXTENT)], 1)
    g = Geometry()
    g.add(top, uv_top, triangles, 0)
    g.add(bottom, uv_under, triangles[:, ::-1], 1)
    # The edge: round the rim, in along the cleft's sides and out again (a loop of the upper side's border).
    last = len(RINGS) - 1
    index = lambda r, s: 1 + r * SPOKES + s
    loop = [index(last, s) for s in range(SPOKES)]
    loop += [index(r, SPOKES - 1) for r in range(last - 1, -1, -1)] + [0]
    loop += [index(r, 0) for r in range(0, last)]
    loop = np.array(loop)
    xy = top[loop, :2]
    if np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]) < 0:
        loop = loop[::-1]  # counter-clockwise from above: outside on the right
    n = len(loop)
    edge = np.concatenate([top[loop], bottom[loop]])
    i = np.arange(n)
    j = (i + 1) % n
    quads = np.concatenate([np.stack([i, n + i, n + j], 1), np.stack([i, n + j, j], 1)])
    g.add(edge, np.concatenate([uv_under[loop], uv_under[loop]]), quads, 1)
    return g


# ------------------------------------------------------------------------------------------------
# Flowers and buds
# ------------------------------------------------------------------------------------------------


def petal_profile(t):
    """A water lily's petal's width along it, of its widest: half at its base, widest before the middle, its tip
    round (an ellipse's)."""
    rise = 0.5 + 0.5 * np.sin(0.5 * math.pi * np.minimum(t / 0.42, 1.0))
    return rise * np.sqrt(np.clip(1.0 - (np.maximum(t - 0.42, 0.0) / 0.58) ** 2, 0.0, 1.0))


def blade(g, base, outward, length, aspect, rise, arch, cup, material, twist=0.0, sections=14, across=9,
          profile=petal_profile):
    """A petal, sepal or stamen from `base` along `outward` (horizontal, away from the flower's axis), rising `rise`
    above the horizontal at its base and `arch` more by its tip, its upper side (towards the axis) hollowed by
    `cup` of its half width and twisted by `twist` radians by its tip. Its texture: u across (0 on its left, seen on
    its upper side with its tip ahead), v from its base to its tip."""
    outward = outward / np.linalg.norm(outward)
    t = 1.0 - (1.0 - np.linspace(0.0, 1.0, sections + 1)) ** 1.6  # finer towards the tip, which rounds
    theta = rise + arch * t
    direction = outward[None, :] * np.cos(theta)[:, None] + UP[None, :] * np.sin(theta)[:, None]
    upper = UP[None, :] * np.cos(theta)[:, None] - outward[None, :] * np.sin(theta)[:, None]
    steps = np.diff(t)[:, None] * 0.5 * (direction[1:] + direction[:-1]) * length
    spine = base[None, :] + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])
    right = np.cross(direction, upper)
    turn = twist * t
    right, upper = (right * np.cos(turn)[:, None] + upper * np.sin(turn)[:, None],
                    upper * np.cos(turn)[:, None] - right * np.sin(turn)[:, None])
    half = 0.5 * aspect * length * profile(t)
    s = np.linspace(-1.0, 1.0, across)
    rows = sections  # the last row is the tip, one vertex
    p = (spine[:rows, None, :] + right[:rows, None, :] * (s[None, :, None] * half[:rows, None, None]) +
         upper[:rows, None, :] * (cup * half[:rows, None, None] * s[None, :, None] ** 2))
    positions = np.concatenate([p.reshape(-1, 3), spine[-1:]])
    uv = np.stack(np.broadcast_arrays(0.5 + 0.5 * s[None, :], 1.0 - t[:rows, None]), -1).reshape(-1, 2)
    uvs = np.concatenate([uv, [[0.5, 0.0]]])
    tip = rows * across
    fan = np.stack([(rows - 1) * across + np.arange(across - 1), np.full(across - 1, tip),
                    (rows - 1) * across + 1 + np.arange(across - 1)], axis=1)
    triangles = np.concatenate([grid_triangles(rows, across), fan])
    # Their normals towards the upper side (the middle's).
    triangles = facing(positions, triangles, upper[np.searchsorted(t, 0.5)])
    g.add(positions, uvs, triangles, material)


def flower_geometry(rng, closed=0.0):
    """A water lily, cupped: four sepals nearly flat beneath it, four whorls of boat-shaped petals (8, 8, 7, 6),
    each inner one shorter and steeper (`closed` radians more so: a flower half open), and three rings of golden
    stamens round the stigma's disc, a little hollow. Materials: 0 petals, 1 sepals, 2 stamens."""
    g = Geometry()
    turn = rng.uniform(0, 2 * math.pi)
    out = lambda a: np.array([math.cos(a), math.sin(a), 0.0])
    for k in range(4):
        a = turn + 0.25 + k * 0.5 * math.pi
        blade(g, out(a) * 0.1 + UP * -0.03, out(a), 0.95, 0.34, 0.06 + 0.3 * closed, 0.22, 0.3, 1, sections=10,
              across=6)
    whorls = [(8, 1.0, 0.42, 0.2, 0.5, 0.42, 0.11, 0.0), (8, 0.92, 0.41, 0.48, 0.45, 0.45, 0.1, 0.006),
              (7, 0.8, 0.4, 0.82, 0.35, 0.48, 0.09, 0.012), (6, 0.66, 0.38, 1.1, 0.25, 0.5, 0.08, 0.018)]
    for w, (count, length, aspect, rise, arch, cup, radius, lift) in enumerate(whorls):
        steeper = closed * (0.6 + 0.4 * w / 3)
        for k in range(count):
            a = turn + (k + 0.5 * (w % 2)) * 2 * math.pi / count + rng.uniform(-0.1, 0.1)
            blade(g, out(a) * radius + UP * lift, out(a), length * rng.uniform(0.93, 1.05), aspect,
                  rise + steeper + rng.uniform(-0.06, 0.06), arch * (1.0 - 0.5 * closed), cup, 0,
                  twist=rng.uniform(-0.1, 0.1))
    stamen = lambda t: np.maximum(1.0 - t ** 3, 0.0) ** 0.5
    for count, length, aspect, rise, radius in ((26, 0.2, 0.2, 1.1, 0.075), (22, 0.16, 0.13, 1.25, 0.065),
                                                (16, 0.12, 0.1, 1.4, 0.055)):
        for k in range(count):
            a = turn + (k + rng.uniform(-0.2, 0.2)) * 2 * math.pi / count
            blade(g, out(a) * radius + UP * 0.012, out(a), length * rng.uniform(0.9, 1.1), aspect,
                  rise + rng.uniform(-0.1, 0.1), 0.55, 0.15, 2, sections=4, across=3, profile=stamen)
    # The stigma's disc: hollow, its rays on the stamens' texture's right half.
    sides, rings = 24, 4
    r = np.linspace(0.0, 1.0, rings + 1)[1:]
    a = np.linspace(0.0, 2 * math.pi, sides, endpoint=False)
    rr, aa = np.meshgrid(r, a, indexing="ij")
    radius = 0.06
    centre = np.array([[0.0, 0.0, 0.026]])
    ring = np.stack([radius * rr * np.cos(aa), radius * rr * np.sin(aa), 0.026 + 0.008 * rr ** 2], -1).reshape(-1, 3)
    positions = np.concatenate([centre, ring])
    uvs = np.concatenate([[[0.75, 0.5]], np.stack([0.75 + 0.22 * rr * np.cos(aa), 0.5 + 0.44 * rr * np.sin(aa)],
                                                  -1).reshape(-1, 2)])
    triangles = [[0, 1 + k, 1 + (k + 1) % sides] for k in range(sides)]
    for i in range(rings - 1):
        for k in range(sides):
            p, q = 1 + i * sides + k, 1 + i * sides + (k + 1) % sides
            triangles += [[p, p + sides, q + sides], [p, q + sides, q]]
    triangles = facing(positions, np.array(triangles), UP)
    g.add(positions, uvs, triangles, 2)
    return g


def bud_ovoid(t):
    """A bud's radius along it (of its length): an egg, widest below the middle, from a narrow neck to a point."""
    t = np.clip(t, 0.0, 1.0)
    return 0.24 * np.sin(math.pi * t ** 0.72) ** 0.72 + 0.03 * (1.0 - t) ** 2


def bud_geometry(rng, opening):
    """A bud along +z, 1 tall: four sepals round an egg, each over a quarter and a little more (alternate ones
    outside their neighbours), the texture's u across each; closed, they meet at its point. Opening, their upper
    halves lean out and narrow to points of their own, and the petals' white egg shows between and above them.
    Materials: 0 sepals, 1 petals."""
    g = Geometry()
    turn = rng.uniform(0, 2 * math.pi)
    t = np.array([0.0, 0.04, 0.1, 0.18, 0.27, 0.37, 0.47, 0.57, 0.66, 0.75, 0.83, 0.9, 0.95])
    reach = 0.9 if opening else 1.0
    z = t * reach
    across = 9
    for q in range(4):
        outside = 1.0 + 0.035 * (q % 2)
        mid = turn + (q + 0.5) * 0.5 * math.pi
        spread = np.linspace(-0.58, 0.58, across) * 0.5 * math.pi  # a little over a quarter
        r = bud_ovoid(z) * outside
        narrow = np.ones_like(t)
        if opening:
            r = r + 0.12 * lp.smoothstep(0.4, 1.0, t) ** 1.5
            narrow = 1.0 - 0.75 * lp.smoothstep(0.55, 1.0, t)
        phi = mid + spread[None, :] * narrow[:, None]
        p = np.stack([r[:, None] * np.cos(phi), r[:, None] * np.sin(phi),
                      np.broadcast_to(z[:, None], phi.shape)], -1).reshape(-1, 3)
        tip_r = 0.0 if not opening else float(r[-1]) * 1.02
        tip = np.array([[tip_r * math.cos(mid), tip_r * math.sin(mid), reach]])
        positions = np.concatenate([p, tip])
        uv = np.stack(np.broadcast_arrays(np.linspace(0.0, 1.0, across)[None, :], 1.0 - t[:, None]),
                      -1).reshape(-1, 2)
        uvs = np.concatenate([uv, [[0.5, 0.0]]])
        n = len(t)
        last = (n - 1) * across
        fan = np.stack([last + np.arange(across - 1), np.full(across - 1, n * across),
                        last + 1 + np.arange(across - 1)], axis=1)
        triangles = np.concatenate([grid_triangles(n, across), fan])
        outward = positions[triangles].mean(axis=1) * np.array([1.0, 1.0, 0.0])
        triangles = facing(positions, triangles, outward + np.array([0.0, 0.0, 1e-3]))
        g.add(positions, uvs, triangles, 0)
    if opening:
        # The petals' egg, from within the sepals to a point above them: a petal's texture over each quarter.
        zz = np.linspace(0.35, 1.0, 12)
        sides = 32
        phi = np.linspace(0.0, 2 * math.pi, sides + 1) + turn
        r = 0.92 * bud_ovoid(zz)
        p = np.stack([r[:, None] * np.cos(phi)[None, :], r[:, None] * np.sin(phi)[None, :],
                      np.broadcast_to(zz[:, None], (len(zz), sides + 1))], -1).reshape(-1, 3)
        uv = np.stack(np.broadcast_arrays(4.0 * np.linspace(0.0, 1.0, sides + 1)[None, :],
                                          1.0 - ((zz - 0.35) / 0.65)[:, None]), -1).reshape(-1, 2)
        triangles = grid_triangles(len(zz), sides + 1)
        outward = p[triangles].mean(axis=1) * np.array([1.0, 1.0, 0.0])
        triangles = facing(p, triangles, outward + np.array([0.0, 0.0, 1e-3]))
        g.add(p, uv, triangles, 1)
    return g


# ------------------------------------------------------------------------------------------------
# Textures that are not cut out of a photo
# ------------------------------------------------------------------------------------------------


def stamen_texture(colour, size=256):
    """Stamens on the left half (pale at the filament's foot, deeper on the anther above), the stigma's disc on the
    right: rays from its middle, yellow on cream."""
    c = lp.srgb_to_linear(np.array(colour, np.float32))
    v = ((np.arange(size) + 0.5) / size)[:, None, None]
    u = ((np.arange(size) + 0.5) / size)[None, :, None]
    pale = lp.srgb_to_linear(np.array([0.98, 0.9, 0.55], np.float32))
    stamens = pale * lp.smoothstep(0.2, 0.6, v) + c * 0.85 * (1 - lp.smoothstep(0.2, 0.6, v))
    stamens = stamens * (0.9 + 0.1 * np.cos(u * 2 * math.pi * 6))
    x, y = (u - 0.75) / 0.22, (v - 0.5) / 0.44
    angle = np.arctan2(y, x)
    ray = 0.5 + 0.5 * np.cos(angle * 16)
    disc = pale * (1 - 0.35 * ray) + c * 0.35 * ray
    disc = disc * (0.8 + 0.2 * np.sqrt(np.minimum(np.hypot(x, y), 1.0)))
    out = np.where(u < 0.5, stamens, disc)
    return lp.linear_to_srgb(out)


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
    parser = argparse.ArgumentParser(prog="build_lilies.py")
    parser.add_argument("--photos", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args(argv)
    args.photos = args.photos.resolve()  # Blender reads relative paths from the .blend file's folder
    args.output = args.output.resolve()
    manifest = json.loads((Path(__file__).parent / "photos.json").read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.context.scene.collection
    photos = {}

    def photo(key):
        if key not in photos:
            print(f"lilies: reading {key}", flush=True)
            photos.clear()  # one at a time: they take hundreds of MB as floats
            photos[key] = load_photo(args.photos / f"{key}.jpg")
        return photos[key]

    # The underside, shared by every pad.
    spec = manifest["underside"]
    under = lp.make_pad(photo(spec["photo"]), spec)
    underside = make_material("LilyPadUnderside", make_image("LilyPadUnderside_color", under.albedo),
                              normal_image("LilyPadUnderside_normal", under.normal),
                              surface_image("LilyPadUnderside_surface", under.roughness))
    templates = []
    for i, (name, spec) in enumerate(sorted(manifest["pads"].items(), key=lambda kv: kv[1]["photo"])):
        print(f"lilies: pad {name}", flush=True)
        pad = lp.make_pad(photo(spec["photo"]), spec)
        material = make_material(f"LilyPad_{name}", make_image(f"LilyPad_{name}_color", pad.albedo),
                                 normal_image(f"LilyPad_{name}_normal", pad.normal),
                                 surface_image(f"LilyPad_{name}_surface", pad.roughness))
        for v in range(spec.get("variants", 1)):
            templates.append((f"LilyPad_{name}_{v}", pad_geometry(pad, np.random.default_rng(1000 + 10 * i + v)),
                              [material, underside]))
        # Turned up opposite the cleft, by a lobe, or a little all round.
        curls = [(0.15, math.pi, 1.2), (0.12, 2.2, 0.9), (0.13, 4.1, 1.0), (0.07, 0.0, math.pi), (0.16, 3.0, 0.7)]
        curled = pad_geometry(pad, np.random.default_rng(2000 + i), curl=curls[i % len(curls)])
        templates.append((f"LilyPadCurled_{name}", curled, [material, underside]))
    # Petals, sepals and stamens.
    spec = manifest["petal"]
    petal = lp.make_petal(photo(spec["photo"]), spec)
    spec = manifest["sepal"]
    sepal = lp.make_petal(photo(spec["photo"]), spec)
    spec = manifest["pinkPetal"]
    pink_petal = lp.make_petal(photo(spec["photo"]), spec)
    photos.clear()
    colours = manifest["colours"]
    white = make_material("LilyPetal_White", make_image("LilyPetal_White_color", petal.albedo),
                          normal_image("LilyPetal_White_normal", petal.normal),
                          surface_image("LilyPetal_White_surface", petal.roughness))
    pink = make_material("LilyPetal_Pink", make_image("LilyPetal_Pink_color", pink_petal.albedo),
                         normal_image("LilyPetal_Pink_normal", pink_petal.normal),
                         surface_image("LilyPetal_Pink_surface", pink_petal.roughness))
    sepals = make_material("LilySepal", make_image("LilySepal_color", sepal.albedo),
                           normal_image("LilySepal_normal", sepal.normal),
                           surface_image("LilySepal_surface", sepal.roughness))
    stamens = make_material("LilyStamen", make_image("LilyStamen_color", stamen_texture(colours["stamens"])),
                            None, surface_image("LilyStamen_surface", np.full((64, 64), 0.55, np.float32)))
    for v, closed in enumerate((0.0, 0.35)):
        templates.append((f"WaterLily_White_{v}", flower_geometry(np.random.default_rng(3001 + v), closed),
                          [white, sepals, stamens]))
        templates.append((f"WaterLily_Pink_{v}", flower_geometry(np.random.default_rng(3011 + v), closed),
                          [pink, sepals, stamens]))
    templates.append(("LilyBud_Closed", bud_geometry(np.random.default_rng(4001), False), [sepals]))
    templates.append(("LilyBud_Opening", bud_geometry(np.random.default_rng(4002), True), [sepals, white]))
    objects = []
    for name, geometry, materials in templates:
        obj = bpy.data.objects.new(name, geometry.mesh(name, materials))
        collection.objects.link(obj)
        objects.append(obj)
        print(f"lilies: {name}: {geometry.count} vertices, {sum(len(t) for t in geometry.triangles)} triangles")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.output, cameras=False)
    if args.blend:
        bpy.context.preferences.filepaths.save_version = 0  # no .blend1 copy of the last build beside it
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()), compress=True)
    if args.preview:
        # In rows on dark water under a morning sun, seen from above at a slant.
        for i, obj in enumerate(objects):
            obj.location = ((i % 6) * 2.4 - 6.0, -(i // 6) * 2.4 + 2.4, 0.02)
        water = bpy.data.materials.new("PreviewWater")
        try:
            water.use_nodes = True
        except AttributeError:
            pass
        bsdf = next(n for n in water.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (0.01, 0.015, 0.012, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.08
        bpy.ops.mesh.primitive_plane_add(size=40.0)
        bpy.context.active_object.data.materials.append(water)
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", type="SUN"))
        sun.rotation_euler = (math.radians(50.0), 0.0, math.radians(30.0))
        collection.objects.link(sun)
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        camera.location = (0.0, -9.0, 8.5)
        camera.rotation_euler = (math.radians(48.0), 0.0, 0.0)
        camera.data.lens = 30.0
        collection.objects.link(camera)
        bpy.context.scene.camera = camera
        export(args.preview, cameras=True)
    # What the photos' licences ask: their authors named beside what is made of them.
    credits = ["Made from these photos by tools/blender/lilies/build_lilies.py:", ""]
    for key, p in manifest["photos"].items():
        credits.append(f"{key}: {p['page']}, by {p['author']}, {p['license']}")
    (args.output.parent / "CREDITS.txt").write_text("\n".join(credits) + "\n", encoding="utf-8")
    print(f"lilies: wrote {args.output}", flush=True)


main()
