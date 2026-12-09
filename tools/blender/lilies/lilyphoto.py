"""Lily pads cut out of photos into a pad's textures and outline (docs/architecture.md §8.22, Zorah).

numpy only, so that Blender's Python runs it (build_lilies.py). A pad is picked in a photo by a point inside it and a
radius that bounds it (photos.json). It is cut from the water by colour, made round again (a photo sees it at an
angle: its outline is an ellipse there), turned so that its cleft points along +x and resampled around the cleft's
apex, where its veins meet. The light the photo saw is taken out (glints filled in, the large-scale shading
flattened) to leave the leaf's own colour, calibrated to a luminance; the veins' relief becomes a normal map, and the
colour a roughness map (wax, rougher where the leaf decays).

Images are float32 arrays (rows, columns, channels) of sRGB-encoded values in [0, 1]; photo points are (x, y) pixels,
y down. A pad's canonical frame has its apex at the origin, its cleft along +x, y down like the photo, and its rim at
most 1 from the apex.
"""

import math

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# ------------------------------------------------------------------------------------------------
# Filters
# ------------------------------------------------------------------------------------------------


def _box_axis(a, r, axis):
    """The mean over 2r + 1 samples along an axis, the edges clamped."""
    if r < 1:
        return a
    a = np.moveaxis(a, axis, 0)
    padded = np.concatenate([np.repeat(a[:1], r + 1, axis=0), a, np.repeat(a[-1:], r, axis=0)], axis=0)
    c = np.cumsum(padded, axis=0, dtype=np.float64)
    out = (c[2 * r + 1 :] - c[: -2 * r - 1]) / (2 * r + 1)
    return np.moveaxis(out.astype(np.float32), 0, axis)


def gauss(a, sigma):
    """A Gaussian blur of `sigma` pixels, as three box filters."""
    if sigma < 0.5:
        return a.astype(np.float32)
    r = max(1, int(round(math.sqrt(4.0 * sigma * sigma + 1.0) / 2.0 - 0.5)))
    for _ in range(3):
        a = _box_axis(_box_axis(a, r, 0), r, 1)
    return a


def masked_gauss(a, m, sigma):
    """The mean of `a` over the mask `m` around each pixel."""
    w = np.maximum(gauss(m.astype(np.float32), sigma), 1e-6)
    if a.ndim == 3:
        return gauss(a * m[..., None], sigma) / w[..., None]
    return gauss(a * m, sigma) / w


def dilate(m, r):
    return gauss(m.astype(np.float32), 0.5 * r) > 0.02 if r > 0 else m


def erode(m, r):
    return ~dilate(~m, r)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dilate_cross(m):
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def _grow(region, mask):
    """Geodesic dilation of `region` inside `mask` until it stops growing (4-connected)."""
    i = 0
    while True:
        grown = _dilate_cross(region) & mask
        i += 1
        if i % 8 == 0 and np.array_equal(grown, region):
            return grown
        region = grown


def reconstruct(seed, mask, factor=4):
    """The parts of `mask` connected to `seed`: grown at 1 / factor of the size through blocks wholly inside (a thin
    gap of water between two pads stays closed there), then to every pixel."""
    h, w = mask.shape
    region = seed & mask
    if factor > 1 and min(h, w) >= 16 * factor:
        hh, ww = h // factor * factor, w // factor * factor
        blocks = (hh // factor, factor, ww // factor, factor)
        small_mask = mask[:hh, :ww].reshape(blocks).all(axis=(1, 3))
        small_seed = seed[:hh, :ww].reshape(blocks).any(axis=(1, 3)) & small_mask
        if small_seed.any():
            small = _grow(small_seed, small_mask)
            up = np.zeros_like(mask)
            up[:hh, :ww] = np.repeat(np.repeat(small, factor, axis=0), factor, axis=1)
            region |= up & mask
    return _grow(region, mask)


def fill_holes(m):
    border = np.zeros_like(m)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return ~reconstruct(border & ~m, ~m)


def _half(a):
    h, w = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
    a = np.pad(a, [(0, h - a.shape[0]), (0, w - a.shape[1])] + [(0, 0)] * (a.ndim - 2), mode="edge")
    return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]


def _double(a, shape):
    """Bilinear upsampling by 2 (texel centres kept), cropped to `shape`."""
    up = np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)
    p = np.pad(up, [(1, 1), (1, 1)] + [(0, 0)] * (up.ndim - 2), mode="edge")
    up = 0.5625 * up + 0.1875 * (p[:-2, 1:-1] + p[1:-1, :-2]) + 0.0625 * p[:-2, :-2]
    up = 0.5 * up + 0.5 * np.pad(up, [(0, 1), (0, 1)] + [(0, 0)] * (up.ndim - 2), mode="edge")[1:, 1:]
    return up[: shape[0], : shape[1]]


def push_pull(img, known):
    """Fills the unknown pixels smoothly from the known ones (a pyramid of masked means)."""
    w = known.astype(np.float32)
    a = img.astype(np.float32) * (w[..., None] if img.ndim == 3 else w)
    levels = []
    while min(w.shape) > 2:
        levels.append((a, w))
        a, w = _half(a), _half(w)
    filled = a / (np.maximum(w, 1e-6)[..., None] if a.ndim == 3 else np.maximum(w, 1e-6))
    for a, w in reversed(levels):
        mean = a / (np.maximum(w, 1e-6)[..., None] if a.ndim == 3 else np.maximum(w, 1e-6))
        t = np.clip(w, 0.0, 1.0)
        t = t[..., None] if a.ndim == 3 else t
        filled = mean * t + _double(filled, w.shape) * (1.0 - t)
    return filled


def sample(img, x, y):
    """Bilinear samples of `img` at pixel coordinates (x, y) (arrays; centres at integers, edges clamped)."""
    h, w = img.shape[:2]
    x = np.clip(np.nan_to_num(x), 0, w - 1.001)
    y = np.clip(np.nan_to_num(y), 0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.0) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


# ------------------------------------------------------------------------------------------------
# Cutting a pad out
# ------------------------------------------------------------------------------------------------


def leaf_score(rgb, kind="green"):
    """Leaf against its surroundings. Green leaves (yellowing, red rims) have far more red or green than blue, where
    water is dark, grey (the sky in it) or blue; a red leaf on mud has more red than green (straw that touches it
    takes cuts)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if kind == "red":
        return (r - g) * 1.5 + (r - b) * 0.5 - 0.05
    return np.maximum(r, g) - b


def cut_pad(photo, cx, cy, radius, threshold=0.07, darkest=0.12, kind="green", cuts=()):
    """The pad around (cx, cy) within `radius`: the window of the photo it lies in, the window's origin and the pad's
    mask there. What lies left of a cut, a directed line (x1, y1, x2, y2) as seen on the photo, is not the pad (a
    neighbour that touches it)."""
    h, w = photo.shape[:2]
    x0, x1 = max(0, int(cx - 1.25 * radius)), min(w, int(cx + 1.25 * radius))
    y0, y1 = max(0, int(cy - 1.25 * radius)), min(h, int(cy + 1.25 * radius))
    win = photo[y0:y1, x0:x1, :3]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    leaf = (leaf_score(win, kind) > threshold) & (win.max(axis=2) > darkest)
    leaf &= (xx - cx) ** 2 + (yy - cy) ** 2 < radius * radius
    for ax, ay, bx, by in cuts:
        leaf &= (bx - ax) * (yy - ay) - (by - ay) * (xx - ax) > 0
    leaf = erode(dilate(leaf, 2), 2)  # close specks between leaf pixels
    seed = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.15 * radius) ** 2
    pad = reconstruct(seed, erode(leaf, 2))  # eroded: thin bridges to neighbours break
    pad = fill_holes(dilate(pad, 2) & leaf)
    pad = erode(dilate(pad, 3), 3)  # smooth the outline's pixel steps
    # Open it: stalks, stems and straws that touch it are thinner than this and go.
    r = max(3, int(0.015 * radius))
    pad &= dilate(reconstruct(seed, erode(pad, r)), r)
    return (x0, y0), pad


def ellipse_frame(mask):
    """The mask's centroid and the symmetric matrix that maps the unit circle to its equivalent ellipse."""
    ys, xs = np.nonzero(mask)
    centre = np.array([xs.mean(), ys.mean()])
    lam, vec = np.linalg.eigh(np.cov(np.stack([xs - centre[0], ys - centre[1]])))
    return centre, vec @ np.diag(2.0 * np.sqrt(lam)) @ vec.T  # a disk of radius r has a variance of r^2 / 4


def _ray_samples(inside_fn, origin, angles, max_r, steps):
    t = np.linspace(0.0, max_r, steps)
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    return t, inside_fn(origin[0] + dx * t, origin[1] + dy * t)


def first_exit(inside_fn, origin, angles, max_r, steps=600):
    """Along rays from `origin`, the distance to the first point outside."""
    t, inside = _ray_samples(inside_fn, origin, angles, max_r, steps)
    outside = ~inside
    outside[:, -1] = True
    return t[np.argmax(outside, axis=1)]


def last_inside(inside_fn, origin, angles, max_r, steps=900):
    """Along rays from `origin`, the distance to the last point inside (0 where none is)."""
    t, inside = _ray_samples(inside_fn, origin, angles, max_r, steps)
    last = steps - 1 - np.argmax(inside[:, ::-1], axis=1)
    return np.where(inside.any(axis=1), t[last], 0.0)


def _mask_fn(mask, xform):
    h, w = mask.shape

    def inside(x, y):
        px, py = xform(x, y)
        xi, yi = np.round(px).astype(np.int64), np.round(py).astype(np.int64)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        out = np.zeros(np.shape(px), bool)
        out[ok] = mask[yi[ok], xi[ok]]
        return out

    return inside


class PadFrame:
    """Where a pad's canonical frame lies in the photo."""

    def __init__(self, centre, ellipse, apex, cleft, radius):
        self.centre, self.ellipse, self.apex, self.cleft, self.radius = centre, ellipse, apex, cleft, radius

    def to_photo(self, qx, qy):
        c, s = math.cos(self.cleft), math.sin(self.cleft)
        ux = self.apex[0] + self.radius * (c * qx - s * qy)
        uy = self.apex[1] + self.radius * (s * qx + c * qy)
        e = self.ellipse
        return self.centre[0] + e[0, 0] * ux + e[0, 1] * uy, self.centre[1] + e[1, 0] * ux + e[1, 1] * uy


def pad_frame(origin, mask, apex_at=None, cleft_toward=None):
    """The canonical frame of a pad cut out at `origin`. The cleft is the outline's deepest notch seen from the
    centroid of the rounded pad; where the lobes overlap it is closed in the mask, and `apex_at` and `cleft_toward`
    (photo points: the apex and a point along the cleft) give it."""
    centre, ellipse = ellipse_frame(mask)
    origin = np.array(origin, float)
    round_mask = _mask_fn(mask, lambda ux, uy: (centre[0] + ellipse[0, 0] * ux + ellipse[0, 1] * uy,
                                                 centre[1] + ellipse[1, 0] * ux + ellipse[1, 1] * uy))
    angles = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    if apex_at is None:
        d = first_exit(round_mask, (0.0, 0.0), angles, 1.6)
        k = 7  # smoothed over 7 degrees: a nick in the rim is no cleft
        smooth = np.convolve(np.concatenate([d[-k:], d, d[:k]]), np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
        i = int(np.argmin(smooth))
        cleft = float(angles[i])
        apex = np.array([math.cos(cleft), math.sin(cleft)]) * float(d[i])
    else:
        inverse = np.linalg.inv(ellipse)
        apex = inverse @ (np.array(apex_at, float) - origin - centre)
        toward = inverse @ (np.array(cleft_toward, float) - origin - centre)
        cleft = math.atan2(toward[1] - apex[1], toward[0] - apex[0])
    rim = last_inside(round_mask, apex, angles, 2.6, steps=1300)
    radius = float(np.max(rim))
    return PadFrame(centre + origin, ellipse, apex, cleft, radius)


# ------------------------------------------------------------------------------------------------
# Textures
# ------------------------------------------------------------------------------------------------


def canonical_grid(size, extent):
    """Canonical coordinates of a size x size texture's texel centres, [-extent, extent] across."""
    t = ((np.arange(size, dtype=np.float32) + 0.5) / size - 0.5) * 2.0 * extent
    return np.meshgrid(t, t)


def resample(img, origin, frame, size, extent):
    """An image of the photo (or of a window of it at `origin`) in the pad's canonical frame."""
    qx, qy = canonical_grid(size, extent)
    px, py = frame.to_photo(qx, qy)
    return sample(img.astype(np.float32), px - origin[0], py - origin[1]).astype(np.float32)


def strokes_mask(shape, origin, strokes):
    """Pixels of a window (at `origin`) under polylines [[x, y, x, y, ...], width] (photo points): what to paint
    over, such as a blade of grass across a leaf."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx += origin[0]
    yy += origin[1]
    out = np.zeros(shape, bool)
    for points, width in strokes:
        p = np.array(points, np.float32).reshape(-1, 2)
        for (ax, ay), (bx, by) in zip(p[:-1], p[1:]):
            dx, dy = bx - ax, by - ay
            t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / max(dx * dx + dy * dy, 1e-6), 0.0, 1.0)
            out |= (xx - ax - t * dx) ** 2 + (yy - ay - t * dy) ** 2 < (0.5 * width) ** 2
    return out


def clone(photo, strokes):
    """A copy of the photo with what lies under each stroke [[x, y, x, y, ...], width, [dx, dy]] copied from (dx, dy)
    away (a clone stamp: a blade of grass across a leaf, a glint along an edge, replaced by the leaf beside them),
    blended in over a few pixels."""
    out = photo.copy()
    h, w = photo.shape[:2]
    for points, width, (dx, dy) in strokes:
        p = np.array(points, np.float32).reshape(-1, 2)
        x0, y0 = max(0, int(p[:, 0].min() - width)), max(0, int(p[:, 1].min() - width))
        x1, y1 = min(w, int(p[:, 0].max() + width) + 1), min(h, int(p[:, 1].max() + width) + 1)
        under = gauss(strokes_mask((y1 - y0, x1 - x0), (x0, y0), [[points, width]]).astype(np.float32), 2.0)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        source = out[np.clip(yy + int(dy), 0, h - 1), np.clip(xx + int(dx), 0, w - 1)]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - under[..., None]) + source * under[..., None]
    return out


def remove_glints(rgb, inside, strength=2.2, painted=None):
    """Fills in specular glints and the sky's reflections (pixels much brighter and greyer than around them) and
    what `painted` marks."""
    lum = rgb @ LUMA
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    local = masked_gauss(lum, inside, 12.0)
    spread = np.sqrt(np.maximum(masked_gauss((lum - local) ** 2, inside, 12.0), 1e-5))
    glint = inside & (lum > local + strength * spread) & (sat < 0.8 * masked_gauss(sat, inside, 12.0))
    glint = dilate(glint, 2)
    if painted is not None:
        glint |= painted
    glint &= inside
    filled = push_pull(rgb, inside & ~glint)
    return np.where(glint[..., None], filled, rgb), glint


def flatten_light(rgb, inside, sigma, keep=0.35):
    """Divides out the large-scale brightness (the light across the pad in the photo), keeping `keep` of it."""
    lin = srgb_to_linear(rgb)
    lum = lin @ LUMA
    low = masked_gauss(lum, inside, sigma)
    target = float(np.median(lum[inside]))
    gain = (target / np.maximum(low, 1e-4)) ** (1.0 - keep)
    return linear_to_srgb(lin * gain[..., None])


def calibrate(rgb, inside, luminance, saturation=1.0):
    """Scales the colours so that the median leaf texel's linear luminance is `luminance`, and their saturation by
    `saturation` (a photo's contrast and colours pushed further than the eye saw them)."""
    lin = srgb_to_linear(rgb)
    gain = luminance / max(float(np.median((lin @ LUMA)[inside])), 1e-4)
    lin = lin * gain
    lum = (lin @ LUMA)[..., None]
    return linear_to_srgb(lum + saturation * (lin - lum))


def relief(rgb, inside, raised=False, fine=1.5, broad=9.0):
    """A height map from the leaf's brightness: the veins are lighter, in grooves on a water lily's upper side and
    ribs beneath (`raised`). It fades out at the rim, where the cut would make a ridge."""
    lum = np.log(np.maximum(srgb_to_linear(rgb) @ LUMA, 1e-4))
    band = masked_gauss(lum, inside, fine) - masked_gauss(lum, inside, broad)
    height = (band if raised else -band) * inside
    rim = smoothstep(0.55, 0.95, gauss(inside.astype(np.float32), 4.0))
    return height * rim


def normal_map(height, strength):
    """Tangent-space normals (x right, y down in the image: the frame's own axes) from a height map."""
    gy, gx = np.gradient(height)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(height)], axis=2)
    return (n / np.linalg.norm(n, axis=2, keepdims=True)).astype(np.float32)


def roughness_map(rgb, inside, gloss, decay=0.35):
    """Wax of roughness `gloss`, varying a little, and up to `decay` rougher where a green leaf decays (darker than
    around it and not green)."""
    lum = srgb_to_linear(rgb) @ LUMA
    r, g = rgb[..., 0], rgb[..., 1]
    around = np.maximum(masked_gauss(lum, inside, 20.0), 1e-4)
    rotten = np.clip((around - lum) / around * 3.0, 0.0, 1.0) * np.clip(1.0 - (g - r) * 6.0, 0.0, 1.0)
    rough = gloss * (0.9 + 0.2 * np.clip(gauss(lum, 6.0) / max(float(np.median(lum[inside])), 1e-4) - 0.5, 0, 1))
    return np.clip(gauss(rough + decay * rotten, 1.0), 0.05, 1.0).astype(np.float32)


def outline(inside_fn, spokes=720):
    """The rim's distance from the apex at `spokes` angles in [-pi, pi) (canonical frame; 0 where a ray meets no
    leaf: into an open cleft)."""
    angles = np.linspace(-math.pi, math.pi, spokes, endpoint=False)
    return angles, last_inside(inside_fn, (0.0, 0.0), angles, 1.2, steps=1200)


class Pad:
    """A pad's textures (size x size, [-extent, extent] of its canonical frame) and outline."""

    def __init__(self, albedo, normal, roughness, coverage, angles, radii, extent):
        self.albedo, self.normal, self.roughness, self.coverage = albedo, normal, roughness, coverage
        self.angles, self.radii, self.extent = angles, radii, extent


# ------------------------------------------------------------------------------------------------
# Petals and sepals
# ------------------------------------------------------------------------------------------------


def whiteness(rgb):
    """Petals against leaves, water and stamens: bright and grey (white, cream, pale pink)."""
    lo, hi = rgb.min(axis=2), rgb.max(axis=2)
    return lo - 0.6 * (hi - lo)


class Petal:
    """A petal's (or sepal's) textures, straightened: u across it (0 at its left edge, 1 at its right, seen on its
    upper side with its tip ahead), v along it (the first row at its base, the last at its tip); and its width along
    it, `profile[i]` at v = (i + 0.5) / len(profile), of its widest, which is `aspect` of its length."""

    def __init__(self, albedo, normal, roughness, profile, aspect):
        self.albedo, self.normal, self.roughness, self.profile, self.aspect = albedo, normal, roughness, profile, aspect


def make_petal(photo, spec, width=512, length=512):
    """A petal from its entry in photos.json: its visible base and its tip (photo points), `width` (more than its
    widest, pixels), and optional from and to (the part of the line from base to tip the texture spans: where
    another petal covers the base, its width there is no petal's), threshold, luminance, keep, gloss and bump. It is
    cut out by its whiteness, within `width` of the line from base to tip and between them; `patch` takes the band
    itself (a blurred sepal, whose edges no colour finds), as wide all along."""
    bx, by = spec["base"]
    tx, ty = spec["tip"]
    axis = np.array([tx - bx, ty - by], np.float64)
    along = float(np.linalg.norm(axis))
    axis /= along
    right = np.array([-axis[1], axis[0]])  # the right-hand side, seen on the photo (y down)
    half = 0.5 * spec["width"]
    rows = 512
    t = (np.arange(rows) + 0.5) / rows
    d = np.linspace(-half, half, int(2 * half) + 1)
    px = bx + axis[0] * along * t[:, None] + right[0] * d[None, :]
    py = by + axis[1] * along * t[:, None] + right[1] * d[None, :]
    rgb = photo[..., :3]
    if spec.get("patch"):
        left_edge, right_edge = np.full(rows, -half), np.full(rows, half)
    else:
        band = sample(rgb, px, py)
        inside = whiteness(band) > spec.get("threshold", 0.4)
        inside = erode(dilate(inside, 2), 2)
        centre = np.abs(d) < 0.08 * half
        seed = np.zeros_like(inside)
        seed[rows // 4 : 3 * rows // 4] = centre[None, :]
        inside = fill_holes(reconstruct(seed & inside, inside, factor=1))
        # Each row's run of petal through the axis (or the run nearest to it).
        left_edge, right_edge = np.zeros(rows), np.zeros(rows)
        for i in range(rows):
            cols = np.nonzero(inside[i])[0]
            if cols.size == 0:
                continue
            k = cols[np.argmin(np.abs(d[cols]))]
            a = k
            while a > 0 and inside[i, a - 1]:
                a -= 1
            b = k
            while b + 1 < d.size and inside[i, b + 1]:
                b += 1
            left_edge[i], right_edge[i] = d[a], d[b]
        smooth = lambda e: np.convolve(np.pad(e, 6, mode="edge"), np.ones(13) / 13.0, "valid")
        left_edge, right_edge = smooth(left_edge), smooth(right_edge)
    widths = right_edge - left_edge
    widest = float(widths.max())
    # The straightened texture: each row from 3% inside the left edge to 3% inside the right (the edges' own pixels
    # mix in what lies behind).
    t_from, t_to = spec.get("from", 0.0), spec.get("to", 1.0)
    tv = t_from + (t_to - t_from) * (np.arange(length) + 0.5) / length
    uu = 0.03 + 0.94 * (np.arange(width) + 0.5) / width
    lo = np.interp(tv, t, left_edge)[:, None]
    hi = np.interp(tv, t, right_edge)[:, None]
    dd = lo + (hi - lo) * uu[None, :]
    sx = bx + axis[0] * along * tv[:, None] + right[0] * dd
    sy = by + axis[1] * along * tv[:, None] + right[1] * dd
    tex = sample(rgb.astype(np.float32), sx, sy).astype(np.float32)
    all_in = np.ones(tex.shape[:2], bool)
    tex = flatten_light(tex, all_in, 0.25 * width, spec.get("keep", 0.5))
    albedo = calibrate(tex, all_in, spec.get("luminance", 0.55))
    height = relief(albedo, all_in, spec.get("raised", False), fine=1.0, broad=6.0)
    normal = normal_map(height, spec.get("bump", 2.0))
    rough = np.clip(spec.get("gloss", 0.5) * (0.9 + 0.2 * gauss(np.random.default_rng(1).random(tex.shape[:2])
                                                                 .astype(np.float32), 3.0)), 0.05, 1.0)
    span = (t >= t_from) & (t <= t_to)
    profile = widths[span] / max(widest, 1e-6)
    return Petal(albedo, normal, rough.astype(np.float32), profile.astype(np.float32),
                 widest / (along * (t_to - t_from)))


def make_pad(photo, spec, size=1024, extent=1.03):
    """A pad from its entry in photos.json (centre, radius, and optional kind, threshold, cuts, apex, toward, clone,
    paint, luminance, saturation, gloss, decay, glints, keep, bump, raised)."""
    cx, cy = spec["centre"]
    origin, mask = cut_pad(photo, cx, cy, spec["radius"], threshold=spec.get("threshold", 0.07),
                           kind=spec.get("kind", "green"), cuts=spec.get("cuts", ()))
    if spec.get("clone"):
        photo = clone(photo[..., :3], spec["clone"])
    frame = pad_frame(origin, mask, spec.get("apex"), spec.get("toward"))
    rgb = resample(photo[..., :3], (0, 0), frame, size, extent)
    coverage = resample(mask.astype(np.float32), origin, frame, size, extent)
    inside = coverage > 0.5
    painted = None
    if spec.get("paint"):
        painted = resample(strokes_mask(mask.shape, origin, spec["paint"]).astype(np.float32), origin, frame, size,
                           extent) > 0.25
    rgb, _ = remove_glints(rgb, inside, spec.get("glints", 2.2), painted)
    rgb = flatten_light(rgb, inside, 0.08 * size, spec.get("keep", 0.35))
    albedo = calibrate(rgb, inside, spec.get("luminance", 0.075), spec.get("saturation", 1.0))
    height = relief(albedo, inside, spec.get("raised", False))
    normal = normal_map(height, spec.get("bump", 6.0))
    rough = roughness_map(albedo, inside, spec.get("gloss", 0.28), spec.get("decay", 0.35))
    # Outside the leaf its own texels carry on, so that mips blend no water into the rim.
    edge = inside & erode(inside, 2)
    albedo = np.where(inside[..., None], albedo, push_pull(albedo, edge))
    rough = np.where(inside, rough, push_pull(rough, edge))
    texel = 2.0 * extent / size
    angles, radii = outline(lambda x, y: sample(coverage, (x / texel) + size / 2 - 0.5, (y / texel) + size / 2 - 0.5)
                            > 0.5)
    return Pad(albedo, normal, rough, coverage, angles, radii, extent)
