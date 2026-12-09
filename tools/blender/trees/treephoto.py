"""Trees, shrubs and ground made from photos (docs/architecture.md §8.31): leaves cut out of photos into a leaf's
textures and outline, and repeating textures of surfaces (bark, a meadow's turf) from a box of a photo.

numpy only, so that Blender's Python runs it (build_trees.py); the filters are the water lilies' (lilyphoto.py) and the
fallen leaves' (leafphoto.py). Images are float32 arrays (rows, columns, channels) of sRGB-encoded values in [0, 1];
photo points are (x, y) pixels, y down.

A leaf (make_leaf) is cut out as leafphoto cuts a fallen leaf: a box round it on a plain background, its blade's base
and tip and length. A photo shows one side of it (`side`: its upper side or its underside), and the other side is
made from it: an underside paler, greyer and rougher with its veins raised, an upper side darker, more saturated and
glossier with its veins sunk. The atlas has the upper side's tile on the left and the underside's on the right, in
the same layout (the underside as seen through the leaf from above), so that one cutout serves both.

A surface (make_surface) is a box of a photo taken square on: its light flattened, its colour calibrated, made to
repeat by cuts along the seams where the image's two ends differ least (Efros and Freeman's image quilting), with a
normal map from its relief and a roughness.
"""

import math

import numpy as np

import leafphoto as lf
import lilyphoto as lp


# ------------------------------------------------------------------------------------------------
# Leaves
# ------------------------------------------------------------------------------------------------


def big_holes(mask, area):
    """The holes in `mask` (regions it encloses) of more than about `area` pixels: insects' bites, which stay holes."""
    holes = lp.fill_holes(mask) & ~mask
    r = max(1, int(round(0.5 * math.sqrt(area))))
    seeds = lp.erode(holes, r)
    return lp.reconstruct(seeds, holes) if seeds.any() else seeds


def cut_leaf(photo, spec):
    """leafphoto.cut_leaf, and: `green` (a leaf pixel's green above its red by at least this much, sRGB: leaves on a
    background of the same brightness, printed text beside them) and `holes` (holes of more pixels than this stay
    holes: a leaf an insect ate through)."""
    x0, y0, x1, y1 = spec["box"]
    window = photo[y0:y1, x0:x1, :3]
    h, w = window.shape[:2]
    margin = max(4, int(0.03 * min(h, w)))
    band = np.zeros((h, w), bool)
    rim = spec.get("rim", "tlbr")  # the box's sides that show the background (a leaf may run off the photo)
    band[:margin, :] |= "t" in rim
    band[-margin:, :] |= "b" in rim
    band[:, :margin] |= "l" in rim
    band[:, -margin:] |= "r" in rim
    distance = lf.background_distance(window, band, spec.get("light", "above"), spec.get("relative", False))
    leaf = lp.gauss(distance, spec.get("smooth", 1.0)) > spec.get("threshold", 6.0)
    if "green" in spec:
        leaf &= lp.gauss(window[..., 1] - window[..., 0], 1.5) > spec["green"]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    for line in spec.get("cuts", ()):
        leaf &= ~lf.left_of(xx, yy, line)
    close = spec.get("close", 2)
    leaf = lp.erode(lp.dilate(leaf, close), close)
    cx, cy = spec.get("inside", (0.5 * (x0 + x1), 0.5 * (y0 + y1)))
    seed = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.02 * min(h, w)) ** 2
    mask = lp.reconstruct(seed, lp.erode(leaf, 1))
    mask = lp.dilate(mask, 1) & leaf
    bitten = big_holes(mask, spec["holes"]) if "holes" in spec else np.zeros_like(mask)
    mask = lp.fill_holes(mask) & ~bitten
    mask = lp.erode(lp.dilate(mask, 2), 2)
    return (x0, y0), mask & ~bitten


def balance(rgb, inside, tint, sigma, keep=0.3):
    """The leaf's colours moved so that its median colour has the chromaticity of `tint` (sRGB; None: as it is), and
    the large-scale shifts of colour across it (light of another colour on one half: shade, the sky) flattened over
    `sigma` texels, keeping `keep` of them."""
    lin = lp.srgb_to_linear(rgb)
    lum = np.maximum(lin @ lp.LUMA, 1e-5)[..., None]
    chroma = lin / lum
    low = np.stack([lp.masked_gauss(chroma[..., c], inside, sigma) for c in range(3)], axis=2)
    middle = np.median(chroma[inside], axis=0)
    chroma = chroma * (middle[None, None, :] / np.maximum(low, 1e-4)) ** (1.0 - keep)
    if tint is not None:
        target = lp.srgb_to_linear(np.asarray(tint, np.float32))
        target = target / max(float(target @ lp.LUMA), 1e-5)
        chroma = chroma * (target / np.maximum(middle, 1e-4))[None, None, :]
    return lp.linear_to_srgb(chroma * lum)


def upper_from_under(rgb, inside, luminance, saturation):
    """A leaf's upper side from its underside: darker and more saturated (no hairs or wax bloom over it), its veins less
    pale against the blade."""
    lin = lp.srgb_to_linear(rgb)
    lum = lin @ lp.LUMA
    broad = lp.masked_gauss(lum, inside, 6.0)
    # The veins stand out lighter beneath; above they are about the blade's colour.
    veins = np.clip(lum / np.maximum(broad, 1e-4), 0.5, 2.0)
    lin = lin / (veins ** 0.6)[..., None]
    return lp.calibrate(lp.linear_to_srgb(lin), inside, luminance, saturation)


def fit_card(x, z, margin):
    """The card round a leaf's outline points (x, z in its frame): a rectangle, its corners (x0, z+), (x1, z+),
    (x1, z-), (x0, z-) with the midrib (z = 0) inside."""
    x0, x1 = float(x.min()) - margin, float(x.max()) + margin
    zp, zn = max(float(z.max()), 0.0) + margin, min(float(z.min()), 0.0) - margin
    return np.array([[x0, zp], [x1, zp], [x1, zn], [x0, zn]])


def card_tile(card, size):
    """The tile round a card (2% to spare)."""
    lo, hi = card.min(axis=0), card.max(axis=0)
    return lf.Tile(0.5 * (lo + hi), 0.51 * float(np.max(hi - lo)), size)


def outline_points(origin, mask, frame, side):
    """The frame coordinates of a mask's rim pixels (mirrored to both sides of the midrib where `side` is not 0)."""
    rim = mask & ~lp.erode(mask, 1)
    ys, xs = np.nonzero(rim)
    x, z = frame.to_frame(xs + origin[0], ys + origin[1])
    if side:
        keep = z * side >= 0.0
        x, z = np.concatenate([x[keep], x[keep]]), np.concatenate([z[keep], -z[keep]])
    return x, z


def sample_tile(img, origin, frame, tile, side, size=None):
    """leafphoto.resample, every texel taken from the `side` of the midrib when `side` is not 0."""
    x, z = tile.grid(size)
    if side:
        z = side * np.abs(z)
    px, py = frame.to_photo(x, z)
    return lp.sample(img.astype(np.float32), px - origin[0], py - origin[1]).astype(np.float32)


def make_leaf(photo, spec, size=512, fine=1024):
    """A leaf from its entry in photos.json (box, base, tip, length, side; optional rim, inside, threshold, light,
    relative, smooth, close, cuts, erase (boxes painted over first), mirror, green, holes, clone, paint, luminance (of
    the side shown), other (the other side's), tint and under_tint (each side's median colour), saturation, keep,
    glints, gloss, bump). Returns a leafphoto.Leaf: the upper side's tile left of the underside's."""
    x0, y0, x1, y1 = spec["box"]
    k = max(1, int(max(x1 - x0, y1 - y0) / (1.3 * fine)))  # leafphoto.reduce's blocks
    if spec.get("erase"):
        # Things beside the leaf that pass for it (a label on the paper under it): painted over in the background's
        # colour, the median of the box's rim.
        rim = np.concatenate([photo[y0, x0:x1], photo[y1 - 1, x0:x1], photo[y0:y1, x0], photo[y0:y1, x1 - 1]])
        photo = photo.copy()
        for ex0, ey0, ex1, ey1 in spec["erase"]:
            photo[ey0:ey1, ex0:ex1, :3] = np.median(rim[:, :3], axis=0)
    photo, reduced = lf.reduce(photo, spec, fine)
    spec = {**spec, **{key: reduced[key] for key in ("box", "base", "tip", "inside", "cuts", "paint", "clone")
                       if key in reduced}}
    if "holes" in spec:
        spec["holes"] = spec["holes"] / float(k * k)
    if spec["clone"]:
        photo = lp.clone(photo, spec["clone"])
    origin, mask = cut_leaf(photo, spec)
    frame = lf.leaf_frame(spec)
    # A leaf that runs off the photo on one side of its midrib: that side made from the other one, mirrored (`mirror`:
    # the side kept, "neg" or "pos" of the frame's z).
    side = {"neg": -1.0, "pos": 1.0}.get(spec.get("mirror"), 0.0)
    # The card holds the blade (the stalk, thin and short on an oak, is left out: the twig's end stands for it).
    blade = lf.opening(mask, max(2, int(0.015 * max(mask.shape))))
    x, z = outline_points(origin, blade, frame, side)
    card = fit_card(x, z, 0.02 * float(x.max() - x.min()))
    tile = card_tile(card, size)
    texel = frame.scale * 2.0 * tile.extent / size
    rgb = sample_tile(lp.gauss(photo[..., :3], 0.45 * texel) if texel > 1.2 else photo[..., :3], (0, 0), frame, tile,
                      side)
    coverage = sample_tile(mask.astype(np.float32), origin, frame, tile, side)
    inside = coverage > 0.5
    known = lp.erode(inside, 2)
    rgb, _ = lp.remove_glints(rgb, inside, spec.get("glints", 2.2))
    rgb = lp.flatten_light(rgb, inside, 0.1 * size, spec.get("keep", 0.5))
    under = spec.get("side", "upper") == "under"
    saturation = spec.get("saturation", 1.0)
    rgb = balance(rgb, inside, spec.get("under_tint" if under else "tint"), 0.15 * size)
    shown = lp.calibrate(rgb, inside, spec.get("luminance", 0.12 if under else 0.06), saturation)
    if under:
        under_albedo = shown
        upper = upper_from_under(shown, inside, spec.get("other", 0.06), 1.25 * saturation)
        upper_albedo = lp.calibrate(balance(upper, inside, spec.get("tint"), 0.15 * size), inside,
                                    spec.get("other", 0.06), 1.0)
    else:
        upper_albedo = shown
        lower = lf.underside(shown, inside)
        under_albedo = lp.calibrate(balance(lower, inside, spec.get("under_tint"), 0.15 * size), inside,
                                    spec.get("other", 0.12), 0.8 * saturation)
    fine_veins, broad = 0.004 * size, 0.02 * size
    bump = spec.get("bump", 1.6)
    upper_normal = lp.normal_map(lp.relief(upper_albedo, inside, False, fine_veins, broad), bump)
    under_normal = lp.normal_map(lp.relief(under_albedo, inside, True, fine_veins, broad), 1.25 * bump)
    gloss = spec.get("gloss", 0.45)
    lum = lp.srgb_to_linear(upper_albedo) @ lp.LUMA
    grain = lp.gauss(lum, 2.0) / max(float(np.median(lum[inside])), 1e-4)
    upper_rough = np.clip(gloss * (0.92 + 0.16 * np.clip(grain - 0.5, 0.0, 1.0)), 0.05, 1.0)
    under_rough = np.clip(upper_rough + 0.2, 0.05, 1.0)

    def spread(image):
        return np.where(known[..., None] if image.ndim == 3 else known, image, lp.push_pull(image, known))

    albedo = np.concatenate([spread(upper_albedo), spread(under_albedo)], axis=1)
    normal = np.concatenate([upper_normal, under_normal], axis=1)
    roughness = np.concatenate([spread(upper_rough.astype(np.float32)), spread(under_rough.astype(np.float32))], axis=1)
    fine_coverage = sample_tile(mask.astype(np.float32), origin, frame, tile, side, fine)
    blade = lf.opening(fine_coverage > 0.5, max(2, int(0.02 * fine)))
    stalk = (fine_coverage > 0.5) & ~lp.dilate(blade, 2)
    leaf = lf.Leaf(albedo.astype(np.float32), normal.astype(np.float32), roughness.astype(np.float32), fine_coverage,
                   stalk, tile)
    leaf.card = card  # the card's corners in the leaf's frame (fit_card)
    return leaf


def stalk_end(leaf):
    """Where a leaf meets its twig, in its frame (metres): the end of its stalk farthest behind the blade's base, or the
    base itself when the cutout has no stalk."""
    rows, cols = np.nonzero(leaf.stalk)
    if len(cols) == 0:
        return 0.0, 0.0
    x, z = leaf.tile.point(cols, rows, leaf.coverage.shape[0])
    k = int(np.argmin(x))
    return (float(x[k]), float(z[k])) if x[k] < 0.0 else (0.0, 0.0)


# ------------------------------------------------------------------------------------------------
# Repeating surfaces
# ------------------------------------------------------------------------------------------------


def seam(error, cyclic=False):
    """The path from the top row to the bottom of `error` (rows, columns) of the least total error, moving at most one
    column a row: per row, the column the cut passes. `cyclic`: it ends in the column it starts in (the rows repeat:
    their last runs on into their first)."""
    h, w = error.shape
    cost = error.astype(np.float64).copy()
    start = int(np.argmin(cost.sum(axis=0))) if cyclic else -1  # the column of the least error overall
    if cyclic:
        cost[0] = np.where(np.arange(w) == start, cost[0], np.inf)
    for y in range(1, h):
        prev = cost[y - 1]
        left = np.concatenate([[np.inf], prev[:-1]])
        right = np.concatenate([prev[1:], [np.inf]])
        cost[y] += np.minimum(np.minimum(left, prev), right)
    path = np.empty(h, np.int64)
    path[-1] = start if cyclic else int(np.argmin(cost[-1]))
    for y in range(h - 2, -1, -1):
        x = path[y + 1]
        lo, hi = max(0, x - 1), min(w, x + 2)
        path[y] = lo + int(np.argmin(cost[y, lo:hi]))
    return path


def wrap_columns(img, overlap, cyclic=False):
    """`img` without its last `overlap` columns, its first `overlap` columns replaced by the last ones up to a seam and
    the first ones after it: its right edge then runs on into its left (it repeats across). `cyclic`: its rows repeat
    too (the seam ends where it starts, so that its last row runs on into its first)."""
    h, w = img.shape[:2]
    width = w - overlap
    left, right = img[:, :overlap], img[:, width:]
    error = ((left - right) ** 2).reshape(h, overlap, -1).sum(axis=2)
    error = lp.gauss(error.astype(np.float32), 1.0)
    error[:, :2] = np.inf  # the seam's feather stays inside the band: its first and last columns are the image's own
    error[:, -2:] = np.inf
    path = seam(error, cyclic)
    columns = np.arange(overlap)[None, :]
    t = np.clip((path[:, None] - columns + 1.5) / 3.0, 0.0, 1.0)  # 1: the right end's, a 3-texel feather
    t = t[..., None] if img.ndim == 3 else t
    out = img[:, :width].copy()
    out[:, :overlap] = right * t + left * (1.0 - t)
    return out


def tileable(img, overlap):
    """`img` made to repeat both ways (overlap texels fewer each way)."""
    across = wrap_columns(img, overlap)
    return np.swapaxes(wrap_columns(np.swapaxes(across, 0, 1), overlap, cyclic=True), 0, 1).copy()


def wrap_gauss(a, sigma):
    """lilyphoto.gauss on a repeating image (its edges wrap round)."""
    pad = int(3 * sigma) + 2
    widths = [(pad, pad), (pad, pad)] + [(0, 0)] * (a.ndim - 2)
    return lp.gauss(np.pad(a, widths, mode="wrap"), sigma)[pad:-pad, pad:-pad]


def wrap_normals(height, strength):
    """lilyphoto.normal_map on a repeating height map."""
    gx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    gy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(height)], axis=2)
    return (n / np.linalg.norm(n, axis=2, keepdims=True)).astype(np.float32)


class Surface:
    """A repeating texture: albedo (sRGB), tangent-space normals (x right, y down the image), roughness, and the metres
    the tile spans."""

    def __init__(self, albedo, normal, roughness, extent):
        self.albedo, self.normal, self.roughness, self.extent = albedo, normal, roughness, extent


def make_surface(photo, spec, size):
    """A repeating texture from its entry in photos.json: `box` (x0, y0, x1, y1, a square of the photo taken square on),
    `extent` (the metres its width spans), `luminance` (the median texel's linear luminance), and optional
    `saturation`, `tint` (the median colour, sRGB), `keep` (the share of the photo's large-scale light kept), `bump`
    (the relief's strength), `fine` and `broad` (the relief's band, metres), `roughness`, `rough_dark` (how much
    rougher the darkest texels are: bark's fissures, the soil between grass)."""
    x0, y0, x1, y1 = spec["box"]
    crop = photo[y0:y1, x0:x1, :3]
    overlap = max(16, size // 8)
    n = size + overlap
    # Averaged over blocks down to about twice the texels, then resampled to them.
    k = max(1, int(min(crop.shape[0], crop.shape[1]) / (2 * n)))
    h, w = crop.shape[0] // k * k, crop.shape[1] // k * k
    small = crop[:h, :w].reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    rgb = lp.sample(small, (xx + 0.5) * small.shape[1] / n - 0.5, (yy + 0.5) * small.shape[0] / n - 0.5)
    everywhere = np.ones((n, n), bool)
    rgb = lp.flatten_light(lp.gauss(rgb, 0.4), everywhere, n / 6.0, spec.get("keep", 0.3))
    rgb = tileable(rgb, overlap)
    tiled = np.ones((size, size), bool)
    if "tint" in spec:
        rgb = balance(rgb, tiled, spec["tint"], size / 4.0, keep=1.0)
    albedo = lp.calibrate(rgb, tiled, spec["luminance"], spec.get("saturation", 1.0))
    texels_per_metre = size / spec["extent"]
    lum = np.log(np.maximum(lp.srgb_to_linear(albedo) @ lp.LUMA, 1e-4))
    fine = max(spec.get("fine", 0.002) * texels_per_metre, 0.6)
    broad = max(spec.get("broad", 0.03) * texels_per_metre, 2.0 * fine)
    height = wrap_gauss(lum, fine) - wrap_gauss(lum, broad)
    normal = wrap_normals(height, spec.get("bump", 3.0))
    dark = np.clip(-(lum - wrap_gauss(lum, broad)) * 0.8, 0.0, 1.0)
    roughness = np.clip(spec.get("roughness", 0.85) + spec.get("rough_dark", 0.1) * dark, 0.05, 1.0)
    return Surface(albedo.astype(np.float32), normal, roughness.astype(np.float32), spec["extent"])
