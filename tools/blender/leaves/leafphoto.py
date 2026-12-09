"""Fallen leaves cut out of photos into a leaf's textures and outline (docs/architecture.md §8.28, the dynamics).

numpy only, so that Blender's Python runs it (build_leaves.py); the filters are the water lilies' (lilyphoto.py). A
leaf is picked in a photo by a box around it (photos.json) on a plain background (a table, slate, felt, asphalt, a
car's paint): the background's colours are learnt from the box's border, and the leaf is what departs from them,
connected to a point inside it. Its frame, in metres: the blade's base (where the stalk meets it) at the origin, x
along the midrib towards the tip (the blade `length` from the base), z across it (to the right of x seen on the photo,
whose view is from above the upper side). The light the photo saw is taken out (glints of water drops and what
`paint` marks filled in, the large-scale shading flattened), the colour calibrated to a luminance, and the veins'
relief made a normal map. Its underside, which no photo shows, is the upper side paler, greyer and rougher, its veins
raised. Variants of its colour age it: browner, from the rim in, in patches.

Images are float32 arrays (rows, columns, channels) of sRGB-encoded values in [0, 1]; photo points are (x, y) pixels,
y down. A leaf's texture tile has its frame's x along its columns and z down its rows.
"""

import math

import numpy as np

import lilyphoto as lp


# ------------------------------------------------------------------------------------------------
# Cutting a leaf out
# ------------------------------------------------------------------------------------------------


def features(rgb, relative=False):
    """Log luminance and two opponent colours (red against green, yellow against blue): what a leaf departs from its
    background by. `relative`: the colours divided by the brightness, which a shadow on a grey background keeps."""
    lum = np.log(np.maximum(lp.srgb_to_linear(rgb) @ lp.LUMA, 1e-4))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    scale = 1.0 / (r + g + b + 0.15) if relative else 1.0
    return np.stack([lum, (r - g) * scale, (0.5 * (r + g) - b) * scale], axis=-1)


def background_distance(window, band, light="above", relative=False):
    """How far each pixel's features lie from the background's (its median over `band`, the window's border), in
    units of their spread there. `light`: "above" counts luminance only where brighter than the background (the leaf's
    shadow on it is no leaf), "both" either way, "none" not at all (colour alone); `relative`: features'."""
    f = features(window, relative)
    ref = f[band]
    median = np.median(ref, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(ref - median), axis=0), np.array([0.06, 0.012, 0.012]))
    d = (f - median) / spread
    if light == "above":
        d[..., 0] = np.maximum(d[..., 0], 0.0)
    elif light == "none":
        d[..., 0] = 0.0
    return np.sqrt(np.sum(d * d, axis=-1))


def left_of(xx, yy, line):
    """Whether points lie left of a directed line (x1, y1, x2, y2), seen on the photo (y down)."""
    ax, ay, bx, by = line
    return (bx - ax) * (yy - ay) - (by - ay) * (xx - ax) < 0


def cut_leaf(photo, spec):
    """The leaf a photos.json entry names: its `box` (x0, y0, x1, y1) of the photo, the leaf's mask there and the
    box's origin. Optional: `inside` (a point of the leaf; the box's middle), `threshold` (in spreads, 6), `light`
    and `relative` (background_distance's; "relative": true for a leaf that casts shadows on paper), `smooth` (pixels the distance is blurred over first, 1) and `close` (the gaps a closing
    bridges, pixels, 2), `cuts` (directed lines: what lies left of one is not the leaf: a neighbour, the stalk's far
    end)."""
    x0, y0, x1, y1 = spec["box"]
    window = photo[y0:y1, x0:x1, :3]
    h, w = window.shape[:2]
    margin = max(4, int(0.03 * min(h, w)))
    band = np.zeros((h, w), bool)
    band[:margin, :] = band[-margin:, :] = band[:, :margin] = band[:, -margin:] = True
    distance = background_distance(window, band, spec.get("light", "above"), spec.get("relative", False))
    leaf = lp.gauss(distance, spec.get("smooth", 1.0)) > spec.get("threshold", 6.0)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    for line in spec.get("cuts", ()):
        leaf &= ~left_of(xx, yy, line)
    close = spec.get("close", 2)
    leaf = lp.erode(lp.dilate(leaf, close), close)  # specks between leaf pixels closed
    cx, cy = spec.get("inside", (0.5 * (x0 + x1), 0.5 * (y0 + y1)))
    seed = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.02 * min(h, w)) ** 2
    mask = lp.reconstruct(seed, lp.erode(leaf, 1))  # eroded: one-pixel bridges to the background break
    mask = lp.fill_holes(lp.dilate(mask, 1) & leaf)
    mask = lp.erode(lp.dilate(mask, 2), 2)  # the outline's pixel steps smoothed
    return (x0, y0), mask


class LeafFrame:
    """Where a leaf's frame lies in the photo: its base (photo point), the unit vector along its midrib, and the
    photo's pixels per metre."""

    def __init__(self, base, axis, scale):
        self.base, self.axis, self.scale = np.asarray(base, float), np.asarray(axis, float), float(scale)

    def to_photo(self, x, z):
        """Photo points of frame points (metres): x along the midrib, z to its right (down the photo for an axis to
        the right)."""
        ax, ay = self.axis
        return (self.base[0] + (ax * x - ay * z) * self.scale, self.base[1] + (ay * x + ax * z) * self.scale)

    def to_frame(self, px, py):
        dx, dy = (np.asarray(px) - self.base[0]) / self.scale, (np.asarray(py) - self.base[1]) / self.scale
        ax, ay = self.axis
        return ax * dx + ay * dy, -ay * dx + ax * dy


def leaf_frame(spec):
    """The frame of a photos.json entry: its `base` and `tip` (photo points) and the blade's `length` (metres)."""
    base, tip = np.asarray(spec["base"], float), np.asarray(spec["tip"], float)
    along = tip - base
    pixels = float(np.linalg.norm(along))
    return LeafFrame(base, along / pixels, pixels / spec["length"])


# ------------------------------------------------------------------------------------------------
# Textures
# ------------------------------------------------------------------------------------------------


class Tile:
    """A square of a leaf's frame, `extent` metres either side of `centre` (x, z), in `size` texels a side."""

    def __init__(self, centre, extent, size):
        self.centre, self.extent, self.size = (float(centre[0]), float(centre[1])), float(extent), int(size)

    def grid(self, size=None):
        """Frame coordinates (x, z) of a size x size image's texel centres over the tile (x along columns)."""
        size = size or self.size
        t = ((np.arange(size, dtype=np.float32) + 0.5) / size - 0.5) * 2.0 * self.extent
        x, z = np.meshgrid(t + self.centre[0], t + self.centre[1])
        return x, z

    def texel(self, x, z, size=None):
        """Texel coordinates (column, row; centres at integers) of frame points."""
        size = size or self.size
        k = size / (2.0 * self.extent)
        return (np.asarray(x) - self.centre[0]) * k + 0.5 * size - 0.5, (np.asarray(z) - self.centre[1]) * k + \
            0.5 * size - 0.5

    def point(self, column, row, size=None):
        """Frame points (x, z) of texel coordinates (column, row; centres at integers)."""
        size = size or self.size
        k = size / (2.0 * self.extent)
        return (np.asarray(column) + 0.5 - 0.5 * size) / k + self.centre[0], \
            (np.asarray(row) + 0.5 - 0.5 * size) / k + self.centre[1]


def leaf_tile(origin, mask, frame, size):
    """The tile round a leaf's mask (4% to spare)."""
    ys, xs = np.nonzero(mask)
    x, z = frame.to_frame(xs + origin[0], ys + origin[1])
    lo, hi = np.array([x.min(), z.min()]), np.array([x.max(), z.max()])
    return Tile(0.5 * (lo + hi), 0.52 * float(np.max(hi - lo)), size)


def resample(img, origin, frame, tile, size=None):
    """An image of the photo (or of a window of it at `origin`) over the tile."""
    x, z = tile.grid(size)
    px, py = frame.to_photo(x, z)
    return lp.sample(img.astype(np.float32), px - origin[0], py - origin[1]).astype(np.float32)


def opening(mask, r):
    """What survives an erosion and a dilation by `r` texels: a leaf's blade without its stalk (and slivers)."""
    return lp.dilate(lp.erode(mask, r), r) & mask


def reduce(photo, spec, fine):
    """The photo's box (and a margin) averaged over blocks of k x k pixels, k such that the box spans about 1.3 texels
    of the `fine` outline per pixel (where it spans more), and the spec's points moved into it: a smaller photo to cut
    out of, and none of its detail finer than the texels alias."""
    x0, y0, x1, y1 = spec["box"]
    k = max(1, int(max(x1 - x0, y1 - y0) / (1.3 * fine)))
    h, w = photo.shape[:2]
    cx0, cy0 = max(0, x0 - 4 * k), max(0, y0 - 4 * k)
    cx1, cy1 = min(w, x1 + 4 * k), min(h, y1 + 4 * k)
    cx1, cy1 = cx0 + (cx1 - cx0) // k * k, cy0 + (cy1 - cy0) // k * k
    crop = photo[cy0:cy1, cx0:cx1, :3]
    small = crop.reshape((cy1 - cy0) // k, k, (cx1 - cx0) // k, k, 3).mean(axis=(1, 3)).astype(np.float32)
    # Points: pixel centres at integers, before and after.
    point = lambda x, y: [(x - cx0 + 0.5) / k - 0.5, (y - cy0 + 0.5) / k - 0.5]
    out = dict(spec)
    out["box"] = [int(round((x0 - cx0) / k)), int(round((y0 - cy0) / k)), int(round((x1 - cx0) / k)),
                  int(round((y1 - cy0) / k))]
    for key in ("base", "tip", "inside"):
        if key in spec:
            out[key] = point(*spec[key])
    out["cuts"] = [point(*c[:2]) + point(*c[2:]) for c in spec.get("cuts", ())]
    points = lambda p: sum((point(*q) for q in np.array(p).reshape(-1, 2).tolist()), [])
    out["paint"] = [[points(p), width / k] for p, width in spec.get("paint", ())]
    out["clone"] = [[points(p), width / k, [dx / k, dy / k]] for p, width, (dx, dy) in spec.get("clone", ())]
    return small, out


def age(rgb, inside, amount, seed, brown=(0.46, 0.25, 0.12)):
    """The leaf `amount` (0 - 1) further on in drying: its colour moved towards `brown` (sRGB), first at the rim and in
    blotches between the veins, its own shading and grain kept; a few darker spots."""
    rng = np.random.default_rng(seed)
    h, w = inside.shape
    lin = lp.srgb_to_linear(rgb)
    lum = lin @ lp.LUMA
    mean = max(float(np.median(lum[inside])), 1e-4)
    detail = np.clip(lp.masked_gauss(lum, inside, 1.5) / np.maximum(lp.masked_gauss(lum, inside, 12.0), 1e-4), 0.4,
                     2.0)
    noise = lp.gauss(rng.random((h, w)).astype(np.float32), 0.05 * w)
    noise = (noise - noise.mean()) / max(float(noise.std()), 1e-6)
    rim = 1.0 - lp.smoothstep(0.0, 0.6, lp.gauss(inside.astype(np.float32), 0.06 * w))
    t = np.clip(amount * (1.6 + 0.8 * noise + 1.4 * rim) - 0.3, 0.0, 1.0)[..., None]
    target = lp.srgb_to_linear(np.array(brown, np.float32)) * (mean / float(lp.srgb_to_linear(
        np.array(brown, np.float32)) @ lp.LUMA)) * 0.85
    browned = target[None, None, :] * detail[..., None]
    out = lin * (1.0 - t) + browned * t
    spots = lp.gauss((rng.random((h, w)) > 0.9993).astype(np.float32), 0.004 * w)
    spots = np.clip(spots / max(float(spots.max()), 1e-6), 0.0, 1.0) * amount
    out = out * (1.0 - 0.55 * spots[..., None])
    return lp.linear_to_srgb(out)


def underside(rgb, inside):
    """A leaf's underside from its upper side: paler and greyer (hairs, wax, no sun on it while it grew)."""
    lin = lp.srgb_to_linear(rgb)
    lum = (lin @ lp.LUMA)[..., None]
    pale = (lum + 0.75 * (lin - lum)) * 1.2 + 0.008
    return np.where(inside[..., None], lp.linear_to_srgb(pale), rgb)


class Leaf:
    """A leaf's textures (an atlas: the upper side's tile on the left, the underside's on the right), its outline's
    coverage over the tile at a finer size, the texels of its stalk there, and its tile."""

    def __init__(self, albedo, normal, roughness, coverage, stalk, tile):
        self.albedo, self.normal, self.roughness = albedo, normal, roughness
        self.coverage, self.stalk, self.tile = coverage, stalk, tile


def make_leaf(photo, spec, size=512, fine=1024):
    """A leaf from its entry in photos.json (box, base, tip, length; optional inside, threshold, light, relative,
    smooth, close, cuts, clone, paint, luminance, saturation, keep, glints, gloss, bump, age, seed). `clone` paints over
    what lies on the leaf with the leaf beside it (lilyphoto.clone), `paint` fills it in smoothly; `age` (0 - 1) browns
    it (age())."""
    photo, spec = reduce(photo, spec, fine)
    if spec["clone"]:
        photo = lp.clone(photo, spec["clone"])
    origin, mask = cut_leaf(photo, spec)
    frame = leaf_frame(spec)
    tile = leaf_tile(origin, mask, frame, size)
    texel = frame.scale * 2.0 * tile.extent / size  # photo pixels per texel
    rgb = resample(lp.gauss(photo[..., :3], 0.45 * texel) if texel > 1.2 else photo[..., :3], (0, 0), frame, tile)
    coverage = resample(mask.astype(np.float32), origin, frame, tile)
    inside = coverage > 0.5
    # The rim's own texels mix in the background: the colour comes from those a little further in.
    known = lp.erode(inside, 2)
    painted = None
    if spec.get("paint"):
        painted = resample(lp.strokes_mask(mask.shape, origin, spec["paint"]).astype(np.float32), origin, frame,
                           tile) > 0.25
    rgb, _ = lp.remove_glints(rgb, inside, spec.get("glints", 2.2), painted)
    rgb = lp.flatten_light(rgb, inside, 0.1 * size, spec.get("keep", 0.5))
    if spec.get("age", 0.0) > 0.0:
        rgb = age(rgb, inside, spec["age"], spec.get("seed", 1))
    albedo = lp.calibrate(rgb, inside, spec.get("luminance", 0.12), spec.get("saturation", 1.0))
    # Veins: grooves on the upper side, ribs beneath.
    fine_veins, broad = 0.004 * size, 0.02 * size
    bump = spec.get("bump", 1.6)
    upper_normal = lp.normal_map(lp.relief(albedo, inside, False, fine_veins, broad), bump)
    under_normal = lp.normal_map(lp.relief(albedo, inside, True, fine_veins, broad), 1.25 * bump)
    gloss = spec.get("gloss", 0.75)
    lum = lp.srgb_to_linear(albedo) @ lp.LUMA
    grain = lp.gauss(lum, 2.0) / max(float(np.median(lum[inside])), 1e-4)
    upper_rough = np.clip(gloss * (0.92 + 0.16 * np.clip(grain - 0.5, 0.0, 1.0)), 0.05, 1.0)
    under_rough = np.clip(upper_rough + 0.1, 0.05, 1.0)
    under_albedo = underside(albedo, inside)
    # Outside the leaf (and in its rim) its own texels carry on, so that mips blend no background into the rim.
    def spread(image):
        return np.where(known[..., None] if image.ndim == 3 else known, image, lp.push_pull(image, known))

    albedo = np.concatenate([spread(albedo), spread(under_albedo)], axis=1)
    normal = np.concatenate([upper_normal, under_normal], axis=1)
    roughness = np.concatenate([spread(upper_rough.astype(np.float32)), spread(under_rough.astype(np.float32))],
                               axis=1)
    fine_coverage = resample(mask.astype(np.float32), origin, frame, tile, fine)
    blade = opening(fine_coverage > 0.5, max(2, int(0.02 * fine)))
    stalk = (fine_coverage > 0.5) & ~lp.dilate(blade, 2)
    return Leaf(albedo.astype(np.float32), normal.astype(np.float32), roughness.astype(np.float32), fine_coverage,
                stalk, tile)


# ------------------------------------------------------------------------------------------------
# Outline
# ------------------------------------------------------------------------------------------------

# Marching squares: per case (corners above the level: 1 top left, 2 top right, 4 bottom right, 8 bottom left), the
# segments between its cell's edges (0 top, 1 right, 2 bottom, 3 left); the saddles (5, 10) joined round the corners
# above the level, as a leaf's thin parts are.
SEGMENTS = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 5: [(3, 2), (1, 0)], 6: [(0, 2)], 7: [(3, 2)],
            8: [(2, 3)], 9: [(2, 0)], 10: [(0, 3), (2, 1)], 11: [(2, 1)], 12: [(1, 3)], 13: [(1, 0)], 14: [(0, 3)]}


def contour(coverage, level=0.5):
    """The longest closed outline of `coverage` above `level`, as (column, row) points (texel centres at integers)."""
    a = np.pad(coverage.astype(np.float64), 1)
    above = a > level
    case = (above[:-1, :-1] * 1 + above[:-1, 1:] * 2 + above[1:, 1:] * 4 + above[1:, :-1] * 8).astype(np.int32)
    rows, cols = np.nonzero((case > 0) & (case < 15))

    def point(r, c, edge):
        """The level's crossing on an edge of cell (r, c), and the edge's key (shared with the neighbour's)."""
        if edge == 0:
            v0, v1, key, p0, p1 = a[r, c], a[r, c + 1], ("h", r, c), (c, r), (c + 1, r)
        elif edge == 2:
            v0, v1, key, p0, p1 = a[r + 1, c], a[r + 1, c + 1], ("h", r + 1, c), (c, r + 1), (c + 1, r + 1)
        elif edge == 3:
            v0, v1, key, p0, p1 = a[r, c], a[r + 1, c], ("v", r, c), (c, r), (c, r + 1)
        else:
            v0, v1, key, p0, p1 = a[r, c + 1], a[r + 1, c + 1], ("v", r, c + 1), (c + 1, r), (c + 1, r + 1)
        t = (level - v0) / (v1 - v0) if v1 != v0 else 0.5
        return key, (p0[0] + t * (p1[0] - p0[0]) - 1.0, p0[1] + t * (p1[1] - p0[1]) - 1.0)

    after, where = {}, {}
    for r, c in zip(rows.tolist(), cols.tolist()):
        for e0, e1 in SEGMENTS[int(case[r, c])]:
            k0, p0 = point(r, c, e0)
            k1, p1 = point(r, c, e1)
            after[k0] = k1
            where[k0], where[k1] = p0, p1
    loops, seen = [], set()
    for start in after:
        if start in seen:
            continue
        loop, key = [], start
        while key not in seen and key in after:
            seen.add(key)
            loop.append(where[key])
            key = after[key]
        loops.append(np.array(loop))
    return max(loops, key=len)


def simplify(points, tolerance):
    """A closed polyline with the points it can do without (Douglas-Peucker, within `tolerance`) left out."""

    def reduce(p):
        keep = np.zeros(len(p), bool)
        keep[0] = keep[-1] = True
        stack = [(0, len(p) - 1)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            a, b = p[i], p[j]
            d = b - a
            length = math.hypot(d[0], d[1])
            q = p[i + 1:j] - a
            if length > 1e-12:
                dist = np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / length
            else:
                dist = np.hypot(q[:, 0], q[:, 1])
            k = int(np.argmax(dist))
            if dist[k] > tolerance:
                keep[i + 1 + k] = True
                stack += [(i, i + 1 + k), (i + 1 + k, j)]
        return p[keep]

    far = int(np.argmax(np.hypot(*(points - points[0]).T)))
    first = reduce(np.concatenate([points[:far + 1]]))
    second = reduce(np.concatenate([points[far:], points[:1]]))
    return np.concatenate([first[:-1], second[:-1]])


def subdivide(points, longest):
    """A closed polyline with its segments longer than `longest` split evenly."""
    out = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        n = max(1, int(math.ceil(math.hypot(*(b - a)) / longest)))
        out += [a + (b - a) * (k / n) for k in range(n)]
    return np.array(out)


def interior_points(coverage, spacing, clearance):
    """Points of a hexagonal grid (texels; `spacing` apart) inside the outline, at least `clearance` from it."""
    inside = lp.erode(coverage > 0.5, max(1, int(round(clearance))))
    h, w = coverage.shape
    points = []
    row = 0
    for y in np.arange(0.5 * spacing, h, spacing * math.sqrt(0.75)):
        for x in np.arange(0.5 * spacing * (1 + row % 2), w, spacing):
            if inside[int(y), int(x)]:
                points.append((x, y))
        row += 1
    return np.array(points, np.float64).reshape(-1, 2)
