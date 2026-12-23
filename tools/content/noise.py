"""Tiling noise for the example generators: seeded, and the same on every machine (no library's random
numbers, no platform's mathematics beyond the four operations)."""

from __future__ import annotations

import random

TINTS = {"grey": (128, 126, 122), "ochre": (150, 122, 86), "moss": (96, 110, 78), "slate": (84, 92, 104),
         "sand": (176, 158, 124), "rust": (134, 82, 58), "chalk": (196, 192, 182)}


def unit(v):
    length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5 or 1.0
    return (v[0] / length, v[1] / length, v[2] / length)


def lattice(rng: random.Random, size: int, cells: int):
    """Smooth noise that tiles: a random lattice of `cells` a side, sampled at `size` a side, 0..1."""
    grid = [[rng.random() for _ in range(cells)] for _ in range(cells)]
    out = []
    for y in range(size):
        fy = y * cells / size
        y0, ty = int(fy) % cells, fy - int(fy)
        ty = ty * ty * (3 - 2 * ty)
        row = []
        for x in range(size):
            fx = x * cells / size
            x0, tx = int(fx) % cells, fx - int(fx)
            tx = tx * tx * (3 - 2 * tx)
            a, b = grid[y0][x0], grid[y0][(x0 + 1) % cells]
            c, d = grid[(y0 + 1) % cells][x0], grid[(y0 + 1) % cells][(x0 + 1) % cells]
            row.append((a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty)
        out.append(row)
    return out


def surface(rng: random.Random, size: int, tint, roughness: float, relief: float = 2.2):
    """A tiling surface from three octaves of noise: base colour, tangent-space normal and
    occlusion / roughness / metalness, each `size` x `size` RGB bytes."""
    coarse, fine, grain = lattice(rng, size, 4), lattice(rng, size, 16), lattice(rng, size, max(8, size // 2))
    height = [[0.55 * coarse[y][x] + 0.3 * fine[y][x] + 0.15 * grain[y][x] for x in range(size)] for y in range(size)]
    colour, normal, orm = bytearray(), bytearray(), bytearray()
    for y in range(size):
        for x in range(size):
            h = height[y][x]
            shade = 0.62 + 0.76 * h
            colour += bytes(min(255, max(0, int(channel * shade))) for channel in tint)
            dx = (height[y][(x + 1) % size] - height[y][x - 1]) * relief
            dy = (height[(y + 1) % size][x] - height[y - 1][x]) * relief
            n = unit((-dx, -dy, 1.0))
            normal += bytes(int(round(v * 127.5 + 127.5)) for v in n)
            rough = min(1.0, max(0.05, roughness + (grain[y][x] - 0.5) * 0.25))
            orm += bytes((int(200 + 55 * h), int(rough * 255), 0))
    return bytes(colour), bytes(normal), bytes(orm)
