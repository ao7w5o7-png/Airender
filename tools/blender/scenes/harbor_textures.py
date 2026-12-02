"""Procedural, tileable texture sets for the harbor scene (harbor.py): colour (sRGB), tangent-space
normal (OpenGL: +y up the image) and roughness, from periodic noise, cells and patterns in numpy.
Arrays are indexed [v, u] with v up, as Blender stores image rows, so they are written unflipped."""

import numpy as np

SIZE = 1024


def periodic_noise(rng, beta, n=SIZE, lowest=1.0, highest=None):
    """Tileable noise with a 1/f^beta power spectrum, zero mean and unit deviation."""
    f = np.fft.fftfreq(n) * n
    fx, fy = np.meshgrid(f, f)
    r = np.hypot(fx, fy)
    amp = np.where(r >= lowest, np.maximum(r, 1e-6) ** (-beta / 2.0), 0.0)
    if highest is not None:
        amp *= np.exp(-((r / highest) ** 2))
    noise = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * amp))
    return ((noise - noise.mean()) / (noise.std() + 1e-12)).astype(np.float32)


def grid(n=SIZE):
    t = (np.arange(n, dtype=np.float32) + 0.5) / n
    return np.meshgrid(t, t)  # u, v


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hash2(i, j, seed):
    """Per-cell random numbers in [0, 1) (integer arrays in)."""
    h = (np.asarray(i, np.int64) * 73856093) ^ (np.asarray(j, np.int64) * 19349663) ^ (seed * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFFFF).astype(np.float32) / float(0x1000000)


def normal_map(height, strength):
    """Height (texels of the texture as unit) to a tangent-space normal map in [0, 1]."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    n = np.stack([-dx, -dy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def cells(u, v, count, seed, jitter=0.85):
    """Tileable jittered-grid cells: the nearest and second nearest feature distances (in cells) and
    the nearest cell's random id."""
    x, y = u * count, v * count
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    f1 = np.full(x.shape, 9.0, np.float32)
    f2 = np.full(x.shape, 9.0, np.float32)
    ident = np.zeros(x.shape, np.float32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            wx, wy = cx % count, cy % count
            px = cx + 0.5 + (hash2(wx, wy, seed) - 0.5) * jitter
            py = cy + 0.5 + (hash2(wx, wy, seed + 1) - 0.5) * jitter
            d = np.hypot(x - px, y - py).astype(np.float32)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            ident = np.where(closer, hash2(wx, wy, seed + 2), ident)
            f1 = np.where(closer, d, f1)
    return f1, f2, ident


def tint(gray, rgb):
    return gray[..., None] * np.asarray(rgb, np.float32)


def plaster(rng):
    stains = periodic_noise(rng, 3.0, lowest=2)
    grain = periodic_noise(rng, 1.0, lowest=64)
    bumps = periodic_noise(rng, 2.2, lowest=8)
    value = 0.93 + 0.035 * stains - 0.05 * smoothstep(1.2, 2.4, stains) + 0.012 * grain
    color = tint(value, (1.0, 0.985, 0.955))
    height = 1.2 * bumps + 0.15 * grain
    rough = 0.86 + 0.05 * grain - 0.04 * stains
    return color, normal_map(height, 0.45), rough


def roof_tiles(rng):
    u, v = grid()
    cols, rows = 10, 8
    x = u * cols
    col = np.floor(x)
    fx = x - col
    y = v * rows + 0.5 * (col % 2)  # courses staggered between neighbouring columns
    course = np.floor(y)
    fy = y - course
    profile = 0.5 + 0.5 * np.cos(2.0 * np.pi * fx)  # caps over the joints, pans between
    lap = 0.35 * fy - 0.35 * smoothstep(0.93, 1.0, fy)  # each tile rises under the next one up
    tile = hash2(col.astype(np.int64), course.astype(np.int64), 11)
    dirt = periodic_noise(rng, 2.6, lowest=2)
    lichen = smoothstep(1.3, 2.0, periodic_noise(rng, 2.0, lowest=6))
    height = 3.0 * profile + 2.0 * lap + 0.15 * periodic_noise(rng, 1.0, lowest=128)
    base = np.stack([0.70 + 0.10 * tile, 0.36 + 0.07 * tile, 0.22 + 0.04 * tile], -1)
    shade = (0.78 + 0.22 * profile) * (0.85 + 0.15 * fy) - 0.06 * dirt
    color = base * shade[..., None]
    color = color * (1 - lichen[..., None] * 0.6) + lichen[..., None] * 0.6 * np.array([0.62, 0.60, 0.42])
    rough = 0.68 + 0.08 * (1 - profile) + 0.1 * lichen
    return color, normal_map(height, 6.0), rough


def cobbles(rng):
    u, v = grid()
    f1, f2, ident = cells(u, v, 18, 21)
    edge = f2 - f1
    stone = smoothstep(0.02, 0.22, edge)
    grain = periodic_noise(rng, 1.4, lowest=48)
    height = 2.5 * np.sqrt(stone) + 0.25 * grain
    gray = (0.50 + 0.18 * ident) * (0.35 + 0.65 * stone) + 0.03 * grain
    color = np.stack([gray * 1.02, gray * 0.98, gray * 0.90], -1)
    color = color * stone[..., None] + (1 - stone[..., None]) * np.array([0.42, 0.38, 0.32])
    rough = 0.92 - 0.2 * stone * (0.5 + 0.5 * ident)
    return color, normal_map(height, 8.0), rough


def ashlar(rng):
    u, v = grid()
    rows, cols = 8, 4
    y = v * rows
    row = np.floor(y)
    x = u * cols + hash2(row.astype(np.int64), 0, 31) * 0.8 + 0.5 * (row % 2)
    col = np.floor(x)
    fx, fy = x - col, y - row
    edge = np.minimum(np.minimum(fx, 1 - fx) * 0.6, np.minimum(fy, 1 - fy) * 0.3 * cols / rows * 2)
    block = smoothstep(0.004, 0.03, edge)
    ident = hash2(np.mod(col, cols).astype(np.int64), row.astype(np.int64), 33)
    weather = periodic_noise(rng, 2.4, lowest=3)
    grain = periodic_noise(rng, 1.2, lowest=64)
    height = 2.0 * block + 0.35 * grain + 0.2 * weather
    gray = (0.80 + 0.10 * ident - 0.05 * weather + 0.025 * grain) * (0.55 + 0.45 * block)
    color = np.stack([gray, gray * 0.955, gray * 0.86], -1)
    rough = 0.84 + 0.06 * grain
    return color, normal_map(height, 5.0), rough


def rock(rng):
    big = periodic_noise(rng, 3.2, lowest=2)
    mid = periodic_noise(rng, 2.0, lowest=8)
    fine = periodic_noise(rng, 1.2, lowest=64)
    ridged = 1.0 - np.abs(mid)
    height = 3.0 * big + 1.5 * ridged + 0.3 * fine
    crev = smoothstep(0.55, 0.95, ridged)
    gray = 0.50 + 0.07 * big + 0.03 * fine - 0.18 * (1 - crev) * 0.5
    color = np.stack([gray * 1.05, gray, gray * 0.90], -1)
    lichen = smoothstep(1.4, 2.2, periodic_noise(rng, 2.0, lowest=6))
    color = color * (1 - 0.5 * lichen[..., None]) + 0.5 * lichen[..., None] * np.array([0.58, 0.56, 0.40])
    rough = 0.88 + 0.05 * fine
    return color, normal_map(height, 7.0), rough


def ground(rng):
    patches = periodic_noise(rng, 3.0, lowest=2)
    grass = periodic_noise(rng, 2.4, lowest=6)
    blades = periodic_noise(rng, 0.8, lowest=96)
    soil = smoothstep(0.6, 1.6, patches)
    green = smoothstep(0.0, 1.5, grass)
    dry = np.array([0.56, 0.50, 0.30])
    scrub = np.array([0.30, 0.34, 0.17])
    earth = np.array([0.50, 0.40, 0.30])
    color = dry * (1 - green[..., None]) + scrub * green[..., None]
    color = color * (1 - soil[..., None]) + earth * soil[..., None]
    color *= (0.88 + 0.12 * blades)[..., None]
    height = 1.0 * grass + 0.6 * blades * (1 - soil)
    rough = 0.93 + 0.04 * blades
    return color, normal_map(height, 3.0), rough


def sand(rng):
    u, v = grid()
    ripples = np.sin(2 * np.pi * (u * 14 + 0.7 * v + 0.12 * periodic_noise(rng, 3.0, lowest=2)))
    fine = periodic_noise(rng, 0.6, lowest=128)
    tone = periodic_noise(rng, 2.6, lowest=2)
    height = 0.6 * ripples + 0.4 * fine
    gray = 0.80 + 0.04 * tone + 0.03 * fine
    color = np.stack([gray, gray * 0.90, gray * 0.72], -1)
    return color, normal_map(height, 2.0), 0.9 + 0.03 * fine


def planks(rng, painted=False):
    u, v = grid()
    count = 6
    x = u * count
    plank = np.floor(x)
    fx = x - plank
    offset = hash2(plank.astype(np.int64), 0, 41)
    grain = np.sin(2 * np.pi * (fx * 3 + 40 * v + 6 * offset) + 3 * periodic_noise(rng, 2.6, lowest=4))
    gap = smoothstep(0.0, 0.03, fx) * smoothstep(0.0, 0.03, 1 - fx)
    joint = smoothstep(0.0, 0.004, np.abs(((v + offset) * 2) % 1.0 - 0.5))
    height = 1.5 * gap * joint + 0.25 * grain
    if painted:
        chips = smoothstep(1.5, 2.1, periodic_noise(rng, 1.8, lowest=12))
        gray = (0.90 + 0.03 * grain) * gap * joint
        color = np.stack([gray, gray, gray], -1) * (1 - chips[..., None]) + chips[..., None] * np.array(
            [0.36, 0.30, 0.24])
        rough = 0.55 + 0.35 * chips
    else:
        gray = (0.55 + 0.12 * offset + 0.05 * grain) * (0.4 + 0.6 * gap * joint)
        color = np.stack([gray, gray * 0.86, gray * 0.70], -1)
        rough = 0.8 + 0.05 * grain
    return color, normal_map(height, 4.0), rough


def foliage(rng):
    u, v = grid()
    f1, f2, ident = cells(u, v, 40, 51, 1.0)
    leaf = smoothstep(0.0, 0.35, f2 - f1)
    clumps = periodic_noise(rng, 2.6, lowest=3)
    height = 1.5 * leaf + 1.2 * clumps
    gray = (0.55 + 0.45 * leaf) * (0.75 + 0.25 * smoothstep(-1.5, 1.5, clumps))
    color = np.stack([gray * (0.85 + 0.25 * ident), gray, gray * 0.85], -1)
    return color, normal_map(height, 5.0), 0.65 + 0.15 * (1 - leaf)


def bark(rng):
    u, v = grid()
    stretched = periodic_noise(rng, 2.0, lowest=4)
    fissure = np.abs(np.sin(2 * np.pi * (u * 9 + 0.35 * stretched)))
    fine = periodic_noise(rng, 1.0, lowest=96)
    height = 2.0 * fissure + 0.3 * fine
    gray = 0.32 + 0.12 * fissure + 0.03 * fine
    color = np.stack([gray, gray * 0.88, gray * 0.76], -1)
    return color, normal_map(height, 5.0), 0.9 + 0.0 * fine


def water(rng):
    """Normal map of a calm sea: wind waves (periodic, integer wave numbers) and ripples on them."""
    u, v = grid()
    height = np.zeros_like(u)
    for k in range(48):
        mag = 2 + int(rng.integers(0, 22))
        angle = rng.normal(0.0, 0.5)  # mostly with the wind
        kx, ky = int(round(mag * np.cos(angle))), int(round(mag * np.sin(angle)))
        if kx == 0 and ky == 0:
            continue
        height += np.sin(2 * np.pi * (kx * u + ky * v) + rng.uniform(0, 2 * np.pi)) / (kx * kx + ky * ky) ** 0.75
    height = height / (height.std() + 1e-9) + 0.15 * periodic_noise(rng, 1.5, lowest=40)
    color = np.full(u.shape + (3,), 1.0, np.float32)
    return color, normal_map(height, 1.6), np.full(u.shape, 1.0, np.float32)


def leaf_cluster(rng, kind):
    """A card of foliage (alpha: the leaves, cut out by the renderer): many leaves or needles drawn over each
    other from the card's middle outwards, each shaded along its length. Not tileable (a card shows it once)."""
    n = SIZE
    color = np.zeros((n, n, 3), np.float32)
    alpha = np.zeros((n, n), np.float32)
    height = np.zeros((n, n), np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    count, length, width = {"broad": (260, 0.10, 0.030), "olive": (320, 0.11, 0.016), "needles": (900, 0.09, 0.004),
                            "scales": (700, 0.05, 0.018)}[kind]
    base = {"broad": (0.34, 0.50, 0.16), "olive": (0.46, 0.52, 0.36), "needles": (0.26, 0.42, 0.14),
            "scales": (0.20, 0.36, 0.13)}[kind]  # sRGB; leaves reflect some 10 - 20 % of green light
    # Twigs from the bottom centre (where the card attaches) spreading up and out; leaves along them.
    for i in range(count):
        t = rng.uniform(0.1, 1.0)
        angle = rng.normal(0.0, 0.75)
        cx = 0.5 + np.sin(angle) * t * 0.42 + rng.normal(0, 0.04)
        cy = 0.08 + np.cos(angle) * t * 0.80 + rng.normal(0, 0.04)
        direction = angle + rng.normal(0.0, 0.8 if kind != "needles" else 1.2)
        L = length * rng.uniform(0.6, 1.2)
        W = width * rng.uniform(0.7, 1.3)
        x0, x1 = int(max(0, (cx - L) * n)), int(min(n, (cx + L) * n))
        y0, y1 = int(max(0, (cy - L) * n)), int(min(n, (cy + L) * n))
        if x1 <= x0 or y1 <= y0:
            continue
        px, py = xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy
        u = px * np.sin(direction) + py * np.cos(direction)  # along the leaf
        v = px * np.cos(direction) - py * np.sin(direction)  # across it
        s = np.clip(u / L, 0, 1)
        half = W * (np.sin(np.pi * s) ** 0.8 if kind != "needles" else 1.0 - 0.6 * s)
        inside = (u > 0) & (u < L) & (np.abs(v) < half)
        tone = rng.uniform(0.75, 1.25)
        shade = (0.65 + 0.35 * s) * tone * (1.0 - 0.35 * (np.abs(v) / np.maximum(half, 1e-6)))
        tint = np.array(base) * np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.8, 1.2)])
        region_c = color[y0:y1, x0:x1]
        region_c[inside] = shade[inside][:, None] * tint
        alpha[y0:y1, x0:x1][inside] = 1.0
        height[y0:y1, x0:x1][inside] = (1.0 - (np.abs(v) / np.maximum(half, 1e-6)) ** 2)[inside] * 0.6 + s[inside] * 0.4
    if kind == "olive":  # silvery undersides showing in places
        silver = (rng.random((n, n)) < 0.25) & (alpha > 0)
        color[silver] = color[silver] * 0.6 + 0.4 * np.array([0.55, 0.58, 0.50])
    color = np.concatenate([color, alpha[..., None]], -1)
    return color, normal_map(height, 3.0), np.where(alpha > 0, 0.55, 1.0).astype(np.float32)


SETS = {
    "plaster": plaster, "roof_tiles": roof_tiles, "cobbles": cobbles, "ashlar": ashlar, "rock": rock,
    "ground": ground, "sand": sand, "planks": planks, "painted": lambda rng: planks(rng, True),
    "foliage": foliage, "bark": bark, "water": water,
    "leaves_broad": lambda rng: leaf_cluster(rng, "broad"), "leaves_olive": lambda rng: leaf_cluster(rng, "olive"),
    "leaves_needles": lambda rng: leaf_cluster(rng, "needles"), "leaves_scales": lambda rng: leaf_cluster(rng, "scales"),
}


def make(name, seed):
    """Colour (sRGB; RGBA when the set cuts out), normal and roughness."""
    color, normal, rough = SETS[name](np.random.default_rng(seed))
    return (np.clip(color, 0, 1).astype(np.float32), normal.astype(np.float32),
            np.clip(rough, 0.02, 1).astype(np.float32))
