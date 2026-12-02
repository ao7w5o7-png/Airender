"""Finer geometry for the harbor scene (harbor.py): houses whose windows and doors are real openings with
reveals, framed and barred windows, louvred shutters, cornices, string courses, quoins, stepped tile courses
with ridge caps, chimneys, balconies with railings and flower pots, drainpipes; trees of branches carrying
cards of cut-out leaves.

Geometry is gathered in numpy (Part) and turned into Blender meshes at once; what repeats (window inserts,
doors, shutters, pots, trees) is built once and instanced by the caller.
"""

import math

import bpy
import numpy as np
from mathutils import Matrix

# --- Gathering polygons --------------------------------------------------------------------------------------
_CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
# Faces by key (x/X: -x/+x side, y/Y, z/Z), counter-clockwise seen from outside.
_CUBE_FACES = {"y": (0, 1, 5, 4), "X": (1, 2, 6, 5), "Y": (2, 3, 7, 6), "x": (3, 0, 4, 7), "Z": (4, 5, 6, 7),
               "z": (3, 2, 1, 0)}


class Part:
    """Polygons with a material name each, in one coordinate frame."""

    def __init__(self):
        self.verts, self.polys, self.mats, self.uvs = [], [], [], []
        self.count = 0

    def poly(self, points, material, uvs=None):
        """One polygon; `uvs` its corners' texture coordinates (else its own plane's, in metres)."""
        points = np.asarray(points, float)
        self.verts.append(points)
        self.polys.append([tuple(range(self.count, self.count + len(points)))])
        self.mats.append([material])
        self.uvs.append([uvs])
        self.count += len(points)

    def polygons(self, points, faces, materials):
        """Many polygons over shared `points`; `materials` one name or one per face."""
        points = np.asarray(points, float)
        self.verts.append(points)
        self.polys.append([tuple(self.count + i for i in f) for f in faces])
        self.mats.append([materials] * len(faces) if isinstance(materials, str) else list(materials))
        self.uvs.append([None] * len(faces))
        self.count += len(points)

    def box(self, lo, hi, material, skip="", matrix=None):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        points = lo + _CUBE * (hi - lo)
        if matrix is not None:
            points = transform(points, matrix)
        faces = [f for k, f in _CUBE_FACES.items() if k not in skip]
        # Each face its own corners: flat shading and per-face texture coordinates.
        self.polygons(np.concatenate([points[list(f)] for f in faces]), [tuple(range(4 * i, 4 * i + 4))
                                                                         for i in range(len(faces))], material)

    def prism(self, profile, start, end, material, closed=True, caps=False):
        """A profile (list of (u, v) in the plane across the axis) swept from `start` to `end` (3D points);
        u along `side`, the horizontal perpendicular, v up."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        axis = end - start
        side = np.cross(axis, [0.0, 0.0, 1.0])
        side = side / (np.linalg.norm(side) + 1e-12) if np.linalg.norm(side) > 1e-9 else np.array([1.0, 0, 0])
        up = np.cross(side, axis / np.linalg.norm(axis))
        ring = np.array([start + side * u + up * v for u, v in profile])
        n = len(profile)
        points = np.concatenate([ring, ring + axis])
        segments = n if closed else n - 1
        faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(segments)]
        # Outwards, away from the profile's middle.
        middle = start + side * np.mean([u for u, _ in profile]) + up * np.mean([v for _, v in profile])
        f = faces[segments // 2]
        normal = np.cross(points[f[1]] - points[f[0]], points[f[3]] - points[f[0]])
        if np.dot(normal, points[f[0]] - middle) < 0:
            faces = [tuple(reversed(face)) for face in faces]
        if caps:
            faces += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        self.polygons(points, faces, material)

    def cylinder(self, radius_bottom, radius_top, bottom, top, segments, material, caps=True):
        bottom, top = np.asarray(bottom, float), np.asarray(top, float)
        axis = top - bottom
        a = axis / np.linalg.norm(axis)
        u = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        t = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        circle = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        points = np.concatenate([bottom + circle * radius_bottom, top + circle * radius_top])
        n = segments
        faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        if caps:
            faces += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        self.polygons(points, faces, material)

    def extend(self, other, matrix=None, rename=None):
        """Another part, moved by `matrix` (4x4), its materials renamed by `rename` (a dict)."""
        start = 0  # where this group's vertices begin in `other`
        for points, polys, mats, uvs in zip(other.verts, other.polys, other.mats, other.uvs):
            self.verts.append(transform(points, matrix) if matrix is not None else points)
            self.polys.append([tuple(i - start + self.count for i in p) for p in polys])
            self.mats.append([rename.get(m, m) for m in mats] if rename else list(mats))
            self.uvs.append(list(uvs))
            self.count += len(points)
            start += len(points)

    def mesh(self, name, smooth=False, rename=None):
        """A Blender mesh with each polygon's own plane as its texture coordinates, in metres; `rename` maps
        placeholder material names (TRIM, SILL, ...) to the scene's."""
        verts = np.concatenate(self.verts) if self.verts else np.zeros((0, 3))
        polys = [p for group in self.polys for p in group]
        mats = [(rename or {}).get(m, m) for group in self.mats for m in group]
        names = sorted(set(mats))
        mesh = bpy.data.meshes.new(name)
        sizes = np.array([len(p) for p in polys], np.int64)
        mesh.vertices.add(len(verts))
        mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
        mesh.loops.add(int(sizes.sum()))
        mesh.loops.foreach_set("vertex_index", np.fromiter((i for p in polys for i in p), np.int64, int(sizes.sum())))
        mesh.polygons.add(len(polys))
        mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]))
        mesh.polygons.foreach_set("loop_total", sizes)
        index = {n: i for i, n in enumerate(names)}
        mesh.polygons.foreach_set("material_index", [index[m] for m in mats])
        mesh.polygons.foreach_set("use_smooth", np.full(len(polys), smooth))
        for n in names:
            mesh.materials.append(bpy.data.materials[n])
        mesh.update()
        face_uvs(mesh)
        given = [u for group in self.uvs for u in group]
        if any(u is not None for u in given):
            layer = mesh.uv_layers[0].data
            uv = np.empty(len(layer) * 2, np.float32)
            layer.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            for start, u in zip(starts, given):
                if u is not None:
                    uv[start:start + len(u)] = u
            layer.foreach_set("uv", uv.ravel())
        mesh.validate()
        return mesh


def transform(points, matrix):
    m = np.array(matrix)
    return points @ m[:3, :3].T + m[:3, 3]


def face_uvs(mesh):
    """Each face's own plane in metres: u horizontal along it, v up its slope (level faces: x and y)."""
    n = len(mesh.polygons)
    if n == 0:
        return
    normals = np.empty(n * 3)
    mesh.polygons.foreach_get("normal", normals)
    totals = np.empty(n, np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    loop_verts = np.empty(len(mesh.loops), np.int64)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    nl = np.repeat(normals.reshape(n, 3), totals, axis=0)
    level = np.abs(nl[:, 2]) > 0.97
    t = np.cross(np.array([0.0, 0.0, 1.0]), nl)
    t[level] = (1.0, 0.0, 0.0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    b = np.cross(nl, t)
    b[level] = (0.0, 1.0, 0.0)
    p = co.reshape(-1, 3)[loop_verts]
    uv = np.stack([np.einsum("ij,ij->i", p, t), np.einsum("ij,ij->i", p, b)], 1)
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())


# --- Walls with openings ----------------------------------------------------------------------------------------
def wall(part, length, bottom, top, openings, material, depth=0.25):
    """A wall in its own frame (x along it from 0 to `length`, its face at y = 0 facing -y, z up) with
    rectangular openings (x0, x1, z0, z1) cut through it, each with its four reveals `depth` deep."""
    zs = sorted({bottom, top, *[z for o in openings for z in (o[2], o[3])]})
    for za, zb in zip(zs, zs[1:]):
        cut = sorted((o[0], o[1]) for o in openings if o[2] <= za and o[3] >= zb)
        x = 0.0
        for x0, x1 in cut + [(length, length)]:
            if x0 > x + 1e-6:
                part.poly([(x, 0, za), (x0, 0, za), (x0, 0, zb), (x, 0, zb)], material)
            x = max(x, x1)
    for x0, x1, z0, z1 in openings:
        part.poly([(x0, 0, z0), (x0, depth, z0), (x0, depth, z1), (x0, 0, z1)], material)  # facing +x
        part.poly([(x1, 0, z1), (x1, depth, z1), (x1, depth, z0), (x1, 0, z0)], material)  # facing -x
        part.poly([(x1, 0, z0), (x1, depth, z0), (x0, depth, z0), (x0, 0, z0)], material)  # the sill's floor
        part.poly([(x0, 0, z1), (x0, depth, z1), (x1, depth, z1), (x1, 0, z1)], material)  # the lintel's soffit


# --- Inserts: what fills an opening (built once, instanced) ---------------------------------------------------
def window_insert(width, height, depth, panes, glass, shutters, open_angle=None, slats=10):
    """A window in an opening's frame (x across from -width/2, z up from the sill, the wall's face at y = 0, its
    inside at y = depth): frame and bars at the back of the reveal, glass, a sill outside, louvred shutters
    folded against the wall (open_angle None) or half open by that angle, or none (shutters None)."""
    p = Part()
    w2 = width / 2
    back = depth - 0.06
    f = 0.06  # frame width
    # The frame around the glass and the bars between its panes.
    p.box((-w2, back, 0), (w2, depth, f), "TRIM", skip="Y")
    p.box((-w2, back, height - f), (w2, depth, height), "TRIM", skip="Y")
    p.box((-w2, back, f), (-w2 + f, depth, height - f), "TRIM", skip="Y")
    p.box((w2 - f, back, f), (w2, depth, height - f), "TRIM", skip="Y")
    cols, rows = panes
    for c in range(1, cols):
        x = -w2 + width * c / cols
        p.box((x - 0.018, back + 0.01, f), (x + 0.018, depth, height - f), "TRIM", skip="Y")
    for r in range(1, rows):
        z = height * r / rows
        p.box((-w2 + f, back + 0.01, z - 0.018), (w2 - f, depth, z + 0.018), "TRIM", skip="Y")
    p.poly([(-w2 + f, depth - 0.03, f), (w2 - f, depth - 0.03, f), (w2 - f, depth - 0.03, height - f),
            (-w2 + f, depth - 0.03, height - f)], glass)
    # The sill: a stone slab out of the wall under the opening.
    p.box((-w2 - 0.08, -0.07, -0.06), (w2 + 0.08, 0.02, 0.0), "SILL", skip="Y")
    if shutters is None:
        return p
    leaf = width / 2
    for side in (-1, 1):
        leaf_part = Part()
        # A leaf in its own frame: hinge at x = 0, extending along +x, 3 cm thick; frame and slats.
        t = 0.035
        leaf_part.box((0, 0, 0), (leaf, t, 0.05), shutters)
        leaf_part.box((0, 0, height - 0.05), (leaf, t, height), shutters)
        leaf_part.box((0, 0, 0.05), (0.05, t, height - 0.05), shutters)
        leaf_part.box((leaf - 0.05, 0, 0.05), (leaf, t, height - 0.05), shutters)
        n = slats
        for k in range(n):
            z0 = 0.06 + (height - 0.12) * k / n
            z1 = z0 + (height - 0.12) / n * 0.95
            # A slat tilted 40 degrees: its lower edge out, its upper in.
            leaf_part.polygons([(0.05, 0.0, z0), (leaf - 0.05, 0.0, z0), (leaf - 0.05, t, z1), (0.05, t, z1)],
                               [(0, 1, 2, 3), (3, 2, 1, 0)], shutters)
        # Hinged at the opening's edge, turned out from the wall by `a` (0: folded flat against it).
        a = open_angle or 0.0
        if side > 0:
            hinge = Matrix.Translation((w2, -0.01, 0)) @ Matrix.Rotation(-a, 4, "Z") @ Matrix.Translation((0, -t, 0))
        else:
            hinge = Matrix.Translation((-w2, -0.01, 0)) @ Matrix.Rotation(math.pi + a, 4, "Z")
        p.extend(leaf_part, hinge)
    return p


def door_insert(width, height, depth, material):
    """A panelled door at the back of its reveal and a step before it (frame as window_insert's)."""
    p = Part()
    w2 = width / 2
    back = depth - 0.08
    p.box((-w2, back, 0), (w2, depth, height), material, skip="Y")
    for x0, x1 in ((-w2 + 0.08, -0.04), (0.04, w2 - 0.08)):
        for z0, z1 in ((0.15, height * 0.45), (height * 0.5, height - 0.15)):
            p.box((x0, back - 0.02, z0), (x1, back, z1), material, skip="Y")
    p.box((-w2 - 0.1, -0.06, height), (w2 + 0.1, 0.0, height + 0.12), "SILL")  # a stone lintel outside
    p.box((-w2 - 0.15, -0.45, -0.18), (w2 + 0.15, back, 0.0), "SILL", skip="Y")  # the step
    return p


def railing(length, height=1.0, spacing=0.12):
    """An iron railing along x from 0 to length at y = 0: top and bottom rails and balusters."""
    p = Part()
    p.box((0, -0.025, height - 0.04), (length, 0.025, height), "IRON")
    p.box((0, -0.015, 0.05), (length, 0.015, 0.09), "IRON")
    for k in range(int(length / spacing) + 1):
        x = min(k * spacing, length - 0.012)
        p.box((x, -0.008, 0.09), (x + 0.016, 0.008, height - 0.04), "IRON", skip="zZ")
    return p


def pot_with_plant(seed, flowers):
    """A terracotta pot and a plant in it (flowers: a material name for blossoms on it, or None)."""
    rng = np.random.default_rng(seed)
    p = Part()
    p.cylinder(0.11, 0.15, (0, 0, 0), (0, 0, 0.24), 10, "POT")
    for k in range(7):
        c = np.array([rng.normal(0, 0.09), rng.normal(0, 0.09), 0.3 + rng.uniform(0, 0.2)])
        blob(p, c, rng.uniform(0.08, 0.13), "PLANT", seed + k)
    if flowers:
        for k in range(10):
            c = np.array([rng.normal(0, 0.12), rng.normal(0, 0.12), 0.38 + rng.uniform(0, 0.22)])
            blob(p, c, 0.035, flowers, seed + 100 + k, subdivisions=0)
    return p


def blob(part, centre, radius, material, seed, subdivisions=1):
    """A small lumpy ball (an icosahedron, subdivided)."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        verts, cache, faces = list(v), {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                cache[key] = len(verts)
                verts.append((verts[a] + verts[b]) / 2)
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        v, f = np.array(verts), faces
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    v = v * (1 + 0.25 * rng.uniform(-1, 1, (len(v), 1))) * radius + np.asarray(centre)
    part.polygons(v, f, material)


# --- Roofs -----------------------------------------------------------------------------------------------------
def gable_roof(part, w, depth, top, pitch, overhang, roof, walls, trim, course=0.38):
    """A gable roof over a w x depth plan (x from -w/2, y from 0, eaves at z = top), its ridge along x: each
    slope in courses of tiles that step down at their lower edges, a ridge of round caps, the roof's thickness at
    its edges, the gables' triangles of wall."""
    o = overhang
    half = depth / 2 + o
    rise = half * math.tan(pitch)
    x0, x1 = -w / 2 - o, w / 2 + o
    ym = depth / 2
    slope = math.hypot(half, rise)
    n = max(3, int(slope / course))
    for sign in (-1, 1):  # front slope (towards -y), back slope
        for k in range(n):
            a, b = k / n, (k + 1) / n
            ya, yb = ym + sign * half * (1 - a), ym + sign * half * (1 - b)
            za, zb = top + rise * a, top + rise * b
            lip = 0.035
            # The course's surface, its lower edge lifted by the lip, and the lip's face.
            quad = [(x0, ya, za + lip), (x1, ya, za + lip), (x1, yb, zb), (x0, yb, zb)]
            step = [(x0, ya, za), (x1, ya, za), (x1, ya, za + lip), (x0, ya, za + lip)]
            if sign > 0:
                quad = [quad[1], quad[0], quad[3], quad[2]]
                step = [step[1], step[0], step[3], step[2]]
            part.poly(quad, roof)
            part.poly(step, roof)
        # The underside and the eave's edge.
        under = [(x0, ym + sign * half, top - 0.12), (x1, ym + sign * half, top - 0.12), (x1, ym, top + rise - 0.12),
                 (x0, ym, top + rise - 0.12)]
        part.poly(under[::-1] if sign < 0 else under, trim)
        edge = [(x0, ym + sign * half, top - 0.12), (x1, ym + sign * half, top - 0.12), (x1, ym + sign * half, top),
                (x0, ym + sign * half, top)]
        part.poly(edge if sign < 0 else edge[::-1], trim)
    # The verges (the roof's thickness along the gables).
    for x, flip in ((x0, True), (x1, False)):
        for sign in (-1, 1):
            q = [(x, ym + sign * half, top - 0.12), (x, ym, top + rise - 0.12), (x, ym, top + rise + 0.03),
                 (x, ym + sign * half, top + 0.03)]
            part.poly(q[::-1] if (flip ^ (sign > 0)) else q, trim)
    # The ridge: half-round caps.
    profile = [(0.13 * math.cos(t), 0.13 * math.sin(t)) for t in np.linspace(0, math.pi, 7)]
    part.prism(profile, (x0 - 0.02, ym, top + rise - 0.02), (x1 + 0.02, ym, top + rise - 0.02), roof, closed=False)
    # The gables: wall up to the roof's underside.
    for x in (-w / 2, w / 2):
        g = [(x, 0, top), (x, depth, top), (x, ym, top + rise * (depth / 2) / half - 0.05)]
        part.poly(g if x > 0 else g[::-1], walls)
    return rise


def chimney(part, x, y, z0, z1, material, cap):
    part.box((x - 0.35, y - 0.3, z0), (x + 0.35, y + 0.3, z1), material, skip="z")
    part.box((x - 0.45, y - 0.4, z1), (x + 0.45, y + 0.4, z1 + 0.08), cap)
    part.box((x - 0.12, y - 0.12, z1 + 0.08), (x + 0.12, y + 0.12, z1 + 0.35), "POT", skip="z")


# --- Trees -----------------------------------------------------------------------------------------------------
def tree(kind, seed):
    """A tree of branches (bark) carrying leaf cards ('LEAVES': a cut-out texture of a leaf cluster, attached at
    its bottom middle). kind: cypress, pine, olive, shrub. z up from the ground at its foot."""
    rng = np.random.default_rng(seed)
    wood, cards = Part(), Part()

    def card(base, direction, size):
        """Two crossed quads of a leaf cluster growing from `base` along `direction`."""
        d = direction / np.linalg.norm(direction)
        side = np.cross(d, rng.normal(size=3))
        side /= np.linalg.norm(side) + 1e-12
        for s in (side, np.cross(d, side)):
            a, b = base - s * size * 0.5, base + s * size * 0.5
            c, e = b + d * size, a + d * size
            cards.poly([a, b, c, e], "LEAVES", uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])

    def branch(start, direction, length, radius, depth):
        d = direction / np.linalg.norm(direction)
        end = start + d * length
        if radius > 0.015:
            wood.cylinder(radius, radius * 0.7, start, end, 6 if depth else 8, "BARK", caps=False)
        if depth == 0:
            return [(end, d)]
        tips = []
        count = {"pine": 3, "olive": 3, "shrub": 3, "cypress": 2}[kind]
        for k in range(count):
            spread = {"pine": 0.7, "olive": 0.8, "shrub": 1.0, "cypress": 0.25}[kind]
            nd = d + rng.normal(0, spread, 3)
            if kind == "pine":
                nd[2] = abs(nd[2]) * 0.4 + 0.15  # umbrella: out more than up
            nd = nd / np.linalg.norm(nd)
            t = rng.uniform(0.55, 1.0)
            tips += branch(start + d * length * t, nd, length * rng.uniform(0.55, 0.75), radius * 0.6, depth - 1)
        return tips

    if kind == "cypress":
        height = 9.0
        wood.cylinder(0.22, 0.05, (0, 0, 0), (0, 0, height * 0.85), 8, "BARK", caps=False)
        for k in range(150):
            z = rng.uniform(0.6, height)
            r = 0.75 * math.sin(math.pi * min(1.0, z / height * 1.02)) ** 0.7 * (1 - z / height * 0.35)
            a = rng.uniform(0, 2 * math.pi)
            base = np.array([math.cos(a) * r * 0.3, math.sin(a) * r * 0.3, z - 0.3])
            out = np.array([math.cos(a), math.sin(a), 2.5])
            card(base, out, rng.uniform(0.7, 1.1) * (0.6 + r))
    else:
        trunk_height, trunk_radius, depth, card_size, per_tip = {
            "pine": (7.5, 0.32, 3, 1.5, 9), "olive": (1.6, 0.25, 3, 1.0, 5), "shrub": (0.2, 0.05, 2, 0.6, 4)}[kind]
        lean = np.array([rng.normal(0, 0.12), rng.normal(0, 0.12), 1.0])
        base = np.zeros(3)
        if kind == "olive":  # a gnarled, forked trunk
            for k in range(3):
                d = lean + rng.normal(0, 0.25, 3)
                d[2] = abs(d[2])
                tips_from = base
                seg_end = tips_from + d / np.linalg.norm(d) * trunk_height / 3
                wood.cylinder(trunk_radius * (1 - k * 0.15), trunk_radius * (0.85 - k * 0.15), tips_from, seg_end, 8,
                              "BARK", caps=False)
                base = seg_end
        else:
            top = base + lean / np.linalg.norm(lean) * trunk_height
            wood.cylinder(trunk_radius, trunk_radius * 0.6, base, top, 8, "BARK", caps=False)
            base = top
        tips = []
        for k in range({"pine": 5, "olive": 4, "shrub": 5}[kind]):
            d = np.array([rng.normal(0, 1), rng.normal(0, 1), {"pine": 0.5, "olive": 0.9, "shrub": 1.2}[kind]])
            length = {"pine": 3.2, "olive": 1.6, "shrub": 0.4}[kind] * rng.uniform(0.8, 1.2)
            tips += branch(base, d, length, trunk_radius * 0.55, depth - 1)
        for end, d in tips:
            for k in range(per_tip):
                out = d + rng.normal(0, 0.6, 3)
                if kind == "pine":
                    out[2] = abs(out[2]) + 0.3  # needle tufts point up
                card(end + rng.normal(0, card_size * 0.25, 3), out, card_size * rng.uniform(0.8, 1.2))
    wood.extend(cards)
    return wood
