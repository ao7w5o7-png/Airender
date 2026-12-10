"""Trees and shrubs grown in numpy (docs/architecture.md §8.31): a skeleton by space colonisation, its branches as
tubes with bark coordinates, and leaf cards in clusters on twigs. build_trees.py makes Blender meshes of what this
returns; nothing here needs Blender.

Coordinates are metres, z up (Blender's frame), the plant's foot at the origin.

Space colonisation (Runions, Lane and Prusinkiewicz, "Modeling Trees with a Space Colonization Algorithm", 2007):
points scattered through the crown's volume each pull the skeleton's node nearest to them (within `influence`); every
pulled node grows a node one `step` towards the mean of its pulls, and points a node comes within `kill` of are used
up. Branches then go where there is room and light, and thin out where they crowd. The radii follow the pipe model: a
node's radius to the power `exponent` is the sum of its children's.
"""

import math

import numpy as np


class Skeleton:
    """Nodes (positions, parents: -1 for a root; a parent always comes before its children) and their radii."""

    def __init__(self, positions, parents):
        self.positions = np.asarray(positions, np.float64)
        self.parents = np.asarray(parents, np.int64)
        self.radii = np.zeros(len(self.positions))

    def children(self):
        lists = [[] for _ in range(len(self.positions))]
        for i, p in enumerate(self.parents):
            if p >= 0:
                lists[p].append(i)
        return lists


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ellipsoid_points(rng, count, centre, radii, shell=0.35, flat_bottom=None):
    """`count` points in an ellipsoid, denser towards its surface (`shell`: the inside's density relative to the rim's),
    none below `flat_bottom` (a height) where given."""
    out = []
    while sum(len(o) for o in out) < count:
        p = rng.uniform(-1.0, 1.0, (4 * count, 3))
        r = np.linalg.norm(p, axis=1)
        keep = (r <= 1.0) & (rng.random(len(p)) < shell + (1.0 - shell) * r ** 3)
        q = centre + p[keep] * radii
        if flat_bottom is not None:
            q = q[q[:, 2] >= flat_bottom]
        out.append(q)
    return np.concatenate(out)[:count]


def colonize(rng, points, roots, directions, step, influence, kill, tropism, jitter=0.15, iterations=400,
             leader=(0.0, 0.0)):
    """Grows a skeleton from `roots` (each growing along its direction until the crown's points pull it, but not above
    them) towards `points`. `tropism`: a vector added to every growth direction (up: light, down: weight); `leader`:
    (height, strength), up added to the growth of the roots' leaders (each one's first child on) below that height: a
    trunk that keeps straight up into its crown."""
    positions = [np.asarray(r, np.float64) for r in roots]
    parents = [-1] * len(roots)
    heading = [normalize(np.asarray(d, np.float64)) for d in directions]
    points = np.asarray(points, np.float64)
    alive = np.ones(len(points), bool)
    nearest = np.full(len(points), -1, np.int64)
    distance = np.full(len(points), np.inf)
    grown = {}  # node -> directions of its children, so that a node does not grow the same child twice
    leads = [True] * len(roots)

    def take(first):
        """Compares the points with the nodes from `first` on (old nodes do not move: only new ones can be nearer)."""
        new = np.asarray(positions[first:])
        if len(new) == 0:
            return
        for start in range(0, len(new), 512):
            block = new[start:start + 512]
            d = np.linalg.norm(points[:, None, :] - block[None, :, :], axis=2)
            k = np.argmin(d, axis=1)
            dk = d[np.arange(len(points)), k]
            closer = dk < distance
            distance[closer] = dk[closer]
            nearest[closer] = first + start + k[closer]

    take(0)
    top = float(np.max(points[:, 2])) if len(points) else 0.0
    tips = list(range(len(roots)))  # the roots' leaders that nothing has pulled yet
    for _ in range(iterations):
        alive &= distance > kill
        pulled = alive & (distance < influence)
        first = len(positions)
        if pulled.any():
            pull = normalize(points[pulled] - np.asarray(positions)[nearest[pulled]])
            sums = {}
            for node, p in zip(nearest[pulled], pull):
                sums[node] = sums.get(node, 0.0) + p
            for node, s in sums.items():
                length = np.linalg.norm(s)
                if length < 0.2:  # pulled about equally every way: it stays
                    continue
                straight = leader[1] if leads[node] and positions[node][2] < leader[0] else 0.0
                d = normalize(s / length + tropism + straight * np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, jitter, 3))
                if any(float(d @ e) > 0.97 for e in grown.get(node, ())):
                    continue
                leads.append(leads[node] and node not in grown)
                grown.setdefault(node, []).append(d)
                positions.append(positions[node] + step * d)
                parents.append(node)
                heading.append(d)
        # The leaders the points did not pull on grow on as they were heading, each until the points pull it: one
        # root's pull must not stop the others (a shrub's stems), which no point might ever pull again.
        pulled_on = set(parents[first:])
        free = []
        for node in tips:
            if node in pulled_on or positions[node][2] > top:
                continue
            d = normalize(heading[node] + 0.3 * tropism + rng.normal(0.0, 0.5 * jitter, 3))
            positions.append(positions[node] + step * d)
            parents.append(node)
            heading.append(heading[node])  # wavers about its heading, not drifting off it
            leads.append(leads[node])
            grown.setdefault(node, []).append(d)
            free.append(len(positions) - 1)
        tips = free
        if len(positions) == first:
            break
        take(first)
        if not alive.any():
            break
    return Skeleton(np.asarray(positions), parents)


def smooth(skeleton, rounds=2, keep=1):
    """Each node moved halfway to the mean of its parent and its children (its first `keep` levels stay)."""
    children = skeleton.children()
    p = skeleton.positions
    depth = np.zeros(len(p), np.int64)
    for i, parent in enumerate(skeleton.parents):
        depth[i] = depth[parent] + 1 if parent >= 0 else 0
    for _ in range(rounds):
        q = p.copy()
        for i, parent in enumerate(skeleton.parents):
            if parent < 0 or depth[i] < keep or not children[i]:
                continue
            q[i] = 0.5 * p[i] + 0.5 * (p[parent] + np.mean(p[children[i]], axis=0)) * 0.5
        p = q
    skeleton.positions = p


def pipe_radii(skeleton, tip, base):
    """The pipe model's radii: tips `tip`, the exponent chosen so that the first root comes to `base`."""
    n = len(skeleton.positions)
    tips_below = np.zeros(n)
    children = skeleton.children()
    for i in range(n - 1, -1, -1):
        if not children[i]:
            tips_below[i] = 1.0
        if skeleton.parents[i] >= 0:
            tips_below[skeleton.parents[i]] += tips_below[i]
    exponent = float(np.clip(math.log(max(tips_below[0], 2.0)) / math.log(base / tip), 1.4, 3.2))
    skeleton.radii = tip * tips_below ** (1.0 / exponent)
    return exponent


def chains(skeleton):
    """The branches as chains of nodes, each with whether it forks off another: a chain starts at a root or at the node
    it forks from, and runs on through the thickest child to a tip."""
    children = skeleton.children()
    out = []
    starts = [(-1, i) for i, p in enumerate(skeleton.parents) if p < 0]
    while starts:
        fork, node = starts.pop()
        chain = ([fork] if fork >= 0 else []) + [node]
        while children[node]:
            ordered = sorted(children[node], key=lambda c: -skeleton.radii[c])
            starts.extend((node, c) for c in ordered[1:])
            node = ordered[0]
            chain.append(node)
        out.append((chain, fork >= 0))
    return out


class Tubes:
    """Triangles of branches: positions, normals, per-corner bark coordinates, the triangles (three vertex indices)
    and per triangle which bark (0: old, 1: young)."""

    def __init__(self):
        self.positions, self.normals, self.triangles, self.corner_uvs, self.bark = [], [], [], [], []
        self.count = 0

    def add(self, positions, normals, triangles, corner_uvs, bark):
        self.positions.append(positions)
        self.normals.append(normals)
        self.triangles.append(triangles + self.count)
        self.corner_uvs.append(corner_uvs)
        self.bark.append(np.full(len(triangles), bark, np.int32))
        self.count += len(positions)

    def arrays(self):
        if not self.positions:
            return (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3, 2)),
                    np.zeros(0, np.int32))
        return (np.concatenate(self.positions), np.concatenate(self.normals), np.concatenate(self.triangles),
                np.concatenate(self.corner_uvs), np.concatenate(self.bark))


def frames(points):
    """Rotation-minimising frames along a polyline (double reflection, Wang et al. 2008): tangents and normals."""
    t = np.zeros_like(points)
    t[1:-1] = points[2:] - points[:-2]
    t[0] = points[1] - points[0]
    t[-1] = points[-1] - points[-2]
    t = normalize(t)
    n = np.zeros_like(points)
    helper = np.array([0.0, 0.0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n[0] = normalize(np.cross(np.cross(t[0], helper), t[0]))
    for i in range(len(points) - 1):
        v1 = points[i + 1] - points[i]
        c1 = float(v1 @ v1)
        if c1 < 1e-16:
            n[i + 1] = n[i]
            continue
        rl = n[i] - (2.0 / c1) * float(v1 @ n[i]) * v1
        tl = t[i] - (2.0 / c1) * float(v1 @ t[i]) * v1
        v2 = t[i + 1] - tl
        c2 = float(v2 @ v2)
        n[i + 1] = rl - (2.0 / c2) * float(v2 @ rl) * v2 if c2 > 1e-16 else rl
    return t, normalize(n)


def tube(tubes, points, radii, sides, extent, bark, v0=0.0, flare=None, rng=None, subdivide=1):
    """A tube along `points` with `radii`, `sides` round, bark coordinates repeating every `extent` metres (u round,
    whole repeats; v along). `flare`: (height, amount, lobes) widens the foot into buttresses."""
    if subdivide > 1:
        # Catmull-Rom points between the nodes: a smoother trunk.
        p = np.concatenate([points[:1], points, points[-1:]])
        r = np.concatenate([radii[:1], radii, radii[-1:]])
        fine, fine_r = [], []
        for i in range(1, len(p) - 2):
            for s in range(subdivide):
                t = s / subdivide
                t2, t3 = t * t, t * t * t
                w = np.array([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                              0.5 * t3 - 0.5 * t2])
                fine.append(w @ p[i - 1:i + 3])
                fine_r.append((1 - t) * r[i] + t * r[i + 1])
        fine.append(points[-1])
        fine_r.append(radii[-1])
        points, radii = np.asarray(fine), np.asarray(fine_r)
    t, n = frames(points)
    b = np.cross(t, n)
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    c, s = np.cos(angles), np.sin(angles)
    radial = c[None, :, None] * n[:, None, :] + s[None, :, None] * b[:, None, :]  # rings x sides x 3
    r = np.repeat(radii[:, None], sides, axis=1)
    if flare is not None:
        height, amount, lobes = flare
        h = points[:, 2] - points[0, 2]
        phase = rng.uniform(0.0, 2.0 * math.pi) if rng is not None else 0.0
        lobe = np.maximum(np.cos(lobes * angles + phase), 0.0) ** 2
        rise = np.exp(-np.maximum(h, 0.0) / height)[:, None]
        r = r * (1.0 + amount * rise * (0.55 + 0.9 * lobe[None, :]))
    positions = points[:, None, :] + r[..., None] * radial
    rings = len(points)
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    repeats = max(1, int(round(2.0 * math.pi * float(radii[0]) / extent)))
    u = np.arange(sides + 1) / sides * repeats  # the seam's corners get u = repeats, the start's 0
    v = v0 + lengths / extent
    index = np.arange(rings * sides).reshape(rings, sides)
    a, bb = index[:-1], np.roll(index, -1, axis=1)[:-1]
    cc, d = np.roll(index, -1, axis=1)[1:], index[1:]
    triangles = np.concatenate([np.stack([a, bb, cc], axis=-1).reshape(-1, 3),
                                np.stack([a, cc, d], axis=-1).reshape(-1, 3)])
    ring_u = np.broadcast_to(u[None, :], (rings, sides + 1))
    ring_v = np.broadcast_to(v[:, None], (rings, sides + 1))
    uv = np.stack([ring_u, ring_v], axis=-1)  # rings x (sides + 1) x 2
    i0 = np.arange(rings - 1)[:, None]
    j0 = np.arange(sides)[None, :]
    corner = lambda di, dj: uv[i0 + di, j0 + dj].reshape(-1, 2)
    uv_a = np.stack([corner(0, 0), corner(0, 1), corner(1, 1)], axis=1)
    uv_b = np.stack([corner(0, 0), corner(1, 1), corner(1, 0)], axis=1)
    corner_uvs = np.concatenate([uv_a, uv_b])
    normals = radial.reshape(-1, 3)
    tubes.add(positions.reshape(-1, 3), normals, triangles, corner_uvs, bark)
    return float(v[-1])


def branch_tubes(skeleton, extent_old, extent_young, young_below, min_radius, rng, flare=None):
    """Tubes along every chain thicker than `min_radius` at its start: sides by girth, the old bark on the parts
    thicker than `young_below` (a chain switches once, where it thins past it). `flare`: tube's, for the chains that
    start at a root (a trunk's buttresses; None: none)."""
    tubes = Tubes()
    for chain, forked in chains(skeleton):
        nodes = np.asarray(chain)
        radii = skeleton.radii[nodes].copy()
        if forked:
            radii[0] = radii[1]  # a fork's chain starts on its parent's axis with its own girth: inside the parent
        if radii.max() < min_radius or len(nodes) < 2:
            continue
        keep = np.nonzero(radii >= 0.5 * min_radius)[0]
        nodes, radii = nodes[: keep[-1] + 1], radii[: keep[-1] + 1]
        if len(nodes) < 2:
            continue
        radii[-1] *= 0.3  # a tip closes to a point
        points = skeleton.positions[nodes]
        sides = int(np.clip(round(2.0 * math.pi * radii[0] / 0.025), 3, 28))
        old = radii >= young_below
        split = int(np.argmin(old)) if not old.all() else len(nodes)
        foot = None if forked else flare
        subdivide = 3 if radii[0] > 0.12 else 1
        v = 0.0
        if split >= 2:
            v = tube(tubes, points[:split], radii[:split], sides, extent_old, 0, flare=foot, rng=rng,
                     subdivide=subdivide)
        if len(nodes) - max(split - 1, 0) >= 2:
            s = max(split - 1, 0)
            young_sides = int(np.clip(round(2.0 * math.pi * radii[s] / 0.02), 3, 16))
            tube(tubes, points[s:], radii[s:], young_sides, extent_young, 1, v0=v * extent_old / extent_young,
                 flare=foot if s == 0 else None, rng=rng, subdivide=subdivide if s == 0 else 1)
    return tubes


class LeafCard:
    """A leaf template's card in its own frame (x along the midrib from the blade's base, z across, metres at the
    template's length): its corners' (x, z), their atlas coordinates, and where it meets its twig. The card's frame is
    the rectangle round the blade, `rect` ((x0, z+), (x1, z+), (x1, z-), (x0, z-)); the card is that rectangle or a
    quadrilateral round the leaf in its plane (`xz`, clockwise as the rectangle's corners), each corner a blend of the
    rectangle's (`weights`, treephoto.card_weights)."""

    def __init__(self, xz, uv, stalk, rect=None, weights=None):
        self.xz, self.uv, self.stalk = np.asarray(xz, np.float64), np.asarray(uv, np.float64), stalk
        self.rect = self.xz if rect is None else np.asarray(rect, np.float64)
        self.weights = np.eye(4) if weights is None else np.asarray(weights, np.float64)


def card_triangles():
    """The card's two triangles over its four corners, facing +y (the leaf's upper side)."""
    return np.array([[0, 1, 2], [0, 2, 3]], np.int64)


def leaf_cards(templates, anchors, directions, ups, lengths, folds, rng):
    """Cards of `templates` (a LeafCard each, picked at random) meeting their twigs at `anchors`, their midribs along
    `directions` and their upper sides towards `ups` (made perpendicular), `lengths` times the template's length.
    A card is flat; its rectangle's corners' normals lean as a leaf folded along its midrib by `folds` (radians) and
    drooping at its tip would, and a quadrilateral's corners blend them as the rectangle's triangles do. Returns
    positions (n x 4 x 3), uvs (n x 4 x 2) and normals (n x 4 x 3)."""
    n = len(anchors)
    pick = rng.integers(0, len(templates), n)
    x = normalize(directions)
    y = normalize(ups - np.sum(ups * x, axis=1, keepdims=True) * x)
    z = np.cross(x, y)
    xz = np.stack([templates[k].rect for k in pick])  # n x 4 x 2
    weights = np.stack([templates[k].weights for k in pick])  # n x 4 x 4
    uv = np.stack([templates[k].uv for k in pick])
    stalk = np.array([templates[k].stalk for k in pick])  # n x 2
    scale = lengths[:, None]
    lx = (xz[..., 0] - stalk[:, None, 0]) * scale
    lz = (xz[..., 1] - stalk[:, None, 1]) * scale
    # The tip droops by about a sixth of the leaf's length: the card tilts down along its midrib.
    reach = np.maximum(lx.max(axis=1, keepdims=True), 1e-3)
    droop = -0.18 * np.maximum(lx, 0.0) ** 2 / reach
    positions = (anchors[:, None, :] + lx[..., None] * x[:, None, :] + lz[..., None] * z[:, None, :]
                 + droop[..., None] * y[:, None, :])
    side = np.sign(xz[..., 1])  # +1 on the +z half
    lean = np.tan(folds)[:, None] * side
    slope = 0.36 * np.maximum(lx, 0.0) / reach  # d(droop)/dx
    normals = normalize(y[:, None, :] - lean[..., None] * z[:, None, :] + slope[..., None] * x[:, None, :])
    if np.array_equal(weights, np.broadcast_to(np.eye(4), weights.shape)):
        return positions, uv, normals  # the rectangles themselves
    # The card's corners as blends of its rectangle's: the same plane and texture mapping, and the rectangle's normals.
    positions = np.einsum("nck,nkd->ncd", weights, positions)
    normals = normalize(np.einsum("nck,nkd->ncd", weights, normals))
    return positions, uv, normals


def twig_points(skeleton, below, rng, spacing):
    """Points along every branch thinner than `below` about `spacing` apart, with the branch's direction there: where
    twigs and leaves grow."""
    p, parents = skeleton.positions, skeleton.parents
    out, dirs, radii = [], [], []
    for i in range(len(p)):
        parent = parents[i]
        if parent < 0 or skeleton.radii[i] >= below:
            continue
        seg = p[i] - p[parent]
        length = float(np.linalg.norm(seg))
        count = rng.poisson(length / spacing)
        for _ in range(count):
            t = rng.random()
            out.append(p[parent] + t * seg)
            dirs.append(seg / max(length, 1e-9))
            radii.append(skeleton.radii[i])
    return np.asarray(out).reshape(-1, 3), np.asarray(dirs).reshape(-1, 3), np.asarray(radii)


def random_perpendicular(rng, d):
    a = normalize(rng.normal(size=d.shape))
    return normalize(a - np.sum(a * d, axis=1, keepdims=True) * d)
