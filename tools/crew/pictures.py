"""Pictures a reviewer can open: a probe's frames as one PNG.

A probe's frame is a .pfm (floats) or a .ppm (8 bits) that the program under test wrote. Neither opens in
a model's image reader, and two files in two folders say less than one sheet: the integration branch's
frame, the delivery's, and their difference enlarged, one above the other. Plain Python (zlib, struct,
array): no imaging library has to be installed where the crew runs.
"""

from __future__ import annotations

import array
import struct
import sys
import zlib
from pathlib import Path

from .store import CrewError


def _header(data: bytes, count: int) -> tuple[list[bytes], int]:
    """The first `count` tokens of a netpbm header (comments skipped) and where the pixels start."""
    tokens: list[bytes] = []
    position = 0
    while len(tokens) < count:
        while position < len(data) and data[position:position + 1].isspace():
            position += 1
        if data[position:position + 1] == b"#":
            position = data.index(b"\n", position) + 1
            continue
        end = position
        while end < len(data) and not data[end:end + 1].isspace():
            end += 1
        if end == position:
            raise CrewError("the image's header ends early")
        tokens.append(data[position:end])
        position = end
    return tokens, position + 1  # one white-space character ends the header


def read_image(path: Path, view: str = "display") -> tuple[int, int, bytes]:
    """An image as (width, height, RGB bytes, rows from the top). A .ppm is taken as it is. A .pfm holds
    floats: display-encoded ones (`view` "display": what a tone mapper wrote) are scaled to 8 bits, linear
    ones (`view` "linear") are gamma-encoded first."""
    data = Path(path).read_bytes()
    if data[:2] == b"P6":
        (_, width, height, top), start = _header(data, 4)
        width, height = int(width), int(height)
        if int(top) != 255:
            raise CrewError(f"{path}: only 8-bit .ppm files are read")
        pixels = data[start:start + width * height * 3]
        if len(pixels) != width * height * 3:
            raise CrewError(f"{path}: the file ends before its {width} x {height} pixels do")
        return width, height, pixels
    if data[:2] in (b"PF", b"Pf"):
        channels = 3 if data[:2] == b"PF" else 1
        (_, width, height, scale), start = _header(data, 4)
        width, height = int(width), int(height)
        values = array.array("f")
        values.frombytes(data[start:start + width * height * channels * 4])
        if len(values) != width * height * channels:
            raise CrewError(f"{path}: the file ends before its {width} x {height} pixels do")
        if (float(scale) < 0) != (sys.byteorder == "little"):
            values.byteswap()
        if view == "linear":
            table = bytes(min(255, int(((index / 4095.0) ** (1.0 / 2.2)) * 255.0 + 0.5)) for index in range(4096))
            encoded = bytes(table[4095 if value >= 1.0 else int(value * 4095.0) if value > 0.0 else 0]
                            for value in values)
        else:
            encoded = bytes(255 if value >= 1.0 else int(value * 255.0 + 0.5) if value > 0.0 else 0
                            for value in values)
        if channels == 1:
            encoded = bytes(byte for value in encoded for byte in (value, value, value))
        row = width * 3
        flipped = b"".join(encoded[offset:offset + row] for offset in range((height - 1) * row, -1, -row))
        return width, height, flipped  # a .pfm stores its rows from the bottom
    raise CrewError(f"{path}: neither a .ppm (P6) nor a .pfm (PF)")


def write_png(path: Path, width: int, height: int, pixels: bytes) -> Path:
    """RGB bytes, rows from the top, as a PNG."""
    row = width * 3
    raw = b"".join(b"\0" + pixels[offset:offset + row] for offset in range(0, height * row, row))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def difference(first: bytes, second: bytes, gain: int) -> bytes:
    """The absolute difference of two images' bytes, enlarged `gain` times: what moved, made visible."""
    table = bytes(min(255, value * gain) for value in range(256))
    return bytes(table[a - b if a > b else b - a] for a, b in zip(first, second))


def sheet(baseline: Path, now: Path, target: Path, view: str = "display", gain: int = 8) -> Path:
    """One PNG a reviewer opens: the baseline's frame on top, the delivery's below it, their difference
    times `gain` at the bottom. Images of different sizes are stacked without a difference."""
    width, height, old = read_image(baseline, view)
    width2, height2, new = read_image(now, view)
    if (width, height) != (width2, height2):
        gap = b"\0" * (abs(width - width2) * 3)
        if width < width2:
            old = b"".join(old[offset:offset + width * 3] + gap for offset in range(0, len(old), width * 3))
        elif width2 < width:
            new = b"".join(new[offset:offset + width2 * 3] + gap for offset in range(0, len(new), width2 * 3))
        return write_png(target, max(width, width2), height + height2, old + new)
    return write_png(target, width, height * 3, old + new + difference(old, new, gain))


def single(image: Path, target: Path, view: str = "display") -> Path:
    width, height, pixels = read_image(image, view)
    return write_png(target, width, height, pixels)
