"""Images as the validators need them: what a file is from its header (no dependencies), what its pixels
say (with Pillow, where it is installed), PNG files a script writes, and review sheets."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

ROLES = ("basecolor", "normal", "orm", "emissive", "height", "opacity", "mask")
COLOUR_ROLES = ("basecolor", "emissive")  # encoded as colour (sRGB); every other role holds linear data


def info(source: bytes | Path) -> dict | None:
    """{"format", "width", "height", "channels", "bits"} of a PNG, JPEG or KTX2 file, or None."""
    if isinstance(source, Path):
        try:
            with open(source, "rb") as stream:
                data = stream.read(1 << 16)
        except OSError:
            return None
    else:
        data = source[:1 << 16]
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        width, height, bits, colour = struct.unpack_from(">IIBB", data, 16)
        return {"format": "png", "width": width, "height": height, "bits": bits,
                "channels": {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}.get(colour, 0)}
    if data[:2] == b"\xff\xd8":
        offset = 2
        while offset + 9 < len(data) and data[offset] == 0xFF:
            marker, size = data[offset + 1], struct.unpack_from(">H", data, offset + 2)[0]
            if marker in (0xC0, 0xC1, 0xC2):
                bits, height, width, channels = struct.unpack_from(">BHHB", data, offset + 4)
                return {"format": "jpeg", "width": width, "height": height, "bits": bits, "channels": channels}
            offset += 2 + size
        return {"format": "jpeg", "width": 0, "height": 0, "bits": 8, "channels": 0}
    if data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        width, height = struct.unpack_from("<II", data, 20)
        return {"format": "ktx2", "width": width, "height": height, "bits": 0, "channels": 0}
    return None


def power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def role_of(name: str) -> str | None:
    """The role a texture's file name ends in: `wall_basecolor.png` is a base colour."""
    stem = Path(name).stem.lower()
    return next((role for role in ROLES if stem.endswith("_" + role)), None)


def stats(path: Path) -> dict | None:
    """Mean and deviation per channel in 0..255, measured on a copy of at most 256 pixels a side. None
    where Pillow is not installed or the file cannot be decoded."""
    try:
        from PIL import Image, ImageStat
    except ImportError:
        return None
    try:
        with Image.open(path) as image:
            image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
            image.thumbnail((256, 256))
            measured = ImageStat.Stat(image)
    except (OSError, ValueError):
        return None
    return {"mean": [round(v, 2) for v in measured.mean], "deviation": [round(v, 2) for v in measured.stddev]}


def png_bytes(width: int, height: int, pixels: bytes, channels: int = 3) -> bytes:
    """A PNG of 8-bit pixels given row by row."""
    if len(pixels) != width * height * channels:
        raise ValueError(f"{len(pixels)} bytes are not {width} x {height} x {channels}")
    row = width * channels
    raw = b"".join(b"\0" + pixels[y * row:(y + 1) * row] for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, {1: 0, 2: 4, 3: 2, 4: 6}[channels], 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def write_png(path: Path, width: int, height: int, pixels: bytes, channels: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(width, height, pixels, channels))
