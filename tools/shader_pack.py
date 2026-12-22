#!/usr/bin/env python3
"""Package every compiled shader declared in a build manifest.

Run after preparing the shader cache. Distribute shaders.airpack by itself under
the shader root. Source trees, debug databases and PSO caches stay on the host.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path


# Keep the little-endian layout and limits in sync with ShaderLoader.cpp.
MAGIC = b"AIRSPK01"
HEADER = struct.Struct("<8sIIII")  # magic, count, directory size, payload size, directory FNV-1a
ENTRY = struct.Struct("<IIII")     # payload offset, stored size, bytecode size, key length, then key
MAX_DIRECTORY = 1 << 20
MAX_SHADER = 64 << 20
EXTENSIONS = {"dxil": ".dxil", "spirv": ".spv"}
KEY = re.compile(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*")


def checksum(directory: bytes) -> int:
    value = 2166136261
    for byte in directory:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def shaders(manifest: Path, target: str) -> dict[str, Path]:
    data = json.loads(manifest.read_bytes())
    if not isinstance(data, dict) or not isinstance(data.get("shaders"), list):
        raise ValueError("missing shaders array")
    paths = {}
    seen = set()
    for entry in data["shaders"]:
        if not isinstance(entry, dict) or entry.get("format") not in EXTENSIONS:
            raise ValueError("invalid shader manifest entry")
        kind = entry["format"]
        if target != "all" and kind != target:
            continue
        output = Path(entry["output"])
        if not output.is_absolute():
            output = manifest.parent / output
        key = f'{entry["name"]}/{output.name}'
        if not KEY.fullmatch(key) or output.suffix != EXTENSIONS[kind] or output.resolve() != manifest.parent / key:
            raise ValueError(f"invalid shader path for {key}")
        if key.casefold() in seen:
            raise ValueError(f"duplicate shader key {key}")
        seen.add(key.casefold())
        paths[key] = output
    if not paths:
        raise ValueError(f"manifest contains no {target} shaders")
    return dict(sorted(paths.items()))


def bytecode(path: Path) -> bytes:
    length = path.stat().st_size
    if not 0 < length <= MAX_SHADER:
        raise ValueError(f"invalid size of {path}")
    raw = path.read_bytes()
    if path.suffix == ".dxil":
        valid = len(raw) >= 32 and raw[:4] == b"DXBC" and int.from_bytes(raw[24:28], "little") == length
    else:
        valid = len(raw) >= 20 and len(raw) % 4 == 0 and raw[:4] == b"\x03\x02\x23\x07"
    if not valid or length != len(raw):
        raise ValueError(f"invalid or incomplete shader {path}")
    return raw


def encode(paths: dict[str, Path]) -> tuple[bytes, bytearray, bytearray]:
    offsets = {}
    directory = bytearray()
    payload = bytearray()
    for key, path in paths.items():
        raw = bytecode(path)
        digest = hashlib.sha256(raw).digest()
        if digest not in offsets:
            compressed = zlib.compress(raw, 9)
            if len(payload) + len(compressed) >= 1 << 32:
                raise ValueError("pack exceeds the 32-bit payload limit")
            offsets[digest] = (len(payload), len(compressed))
            payload.extend(compressed)
        directory.extend(ENTRY.pack(*offsets[digest], len(raw), len(key)))
        directory.extend(key.encode("ascii"))
    if len(directory) > MAX_DIRECTORY:
        raise ValueError("shader directory exceeds its size limit")
    header = HEADER.pack(MAGIC, len(paths), len(directory), len(payload), checksum(directory))
    return header, directory, payload


def verify(paths: dict[str, Path], pack: Path) -> dict:
    """Validate the index, decompress and compare every variant to the actual build."""
    with pack.open("rb") as stream:
        magic, count, index_size, data_size, expected = HEADER.unpack(stream.read(HEADER.size))
        base = HEADER.size + index_size
        if magic != MAGIC or count != len(paths) or index_size > MAX_DIRECTORY or base + data_size != pack.stat().st_size:
            raise ValueError("invalid pack header or variant count")
        index = stream.read(index_size)
        if checksum(index) != expected:
            raise ValueError("shader directory checksum mismatch")
        cursor = total = 0
        offsets = set()
        for key, path in paths.items():
            offset, stored, size, length = ENTRY.unpack_from(index, cursor)
            cursor += ENTRY.size
            if (index[cursor:cursor + length] != key.encode("ascii") or offset + stored > data_size
                    or not 6 <= stored <= MAX_SHADER + (1 << 20) or not 0 < size <= MAX_SHADER):
                raise ValueError(f"invalid directory entry for {key}")
            cursor += length
            stream.seek(base + offset)
            decoder = zlib.decompressobj()
            decoded = decoder.decompress(stream.read(stored), size + 1)
            if not decoder.eof or decoder.unused_data or len(decoded) != size or decoded != bytecode(path):
                raise ValueError(f"stale or damaged shader {key}")
            offsets.add(offset)
            total += size
        if cursor != len(index):
            raise ValueError("trailing shader directory data")
    return {"variants": count, "unique": len(offsets), "inputBytes": total, "packedBytes": base + data_size}


def prepare_pack(manifest: Path, output: Path | None = None, *, target: str = "all", verify_only: bool = False) -> dict:
    manifest = manifest.resolve()
    paths = shaders(manifest, target)
    output = (output or manifest.with_name("shaders.airpack")).resolve()
    if output == manifest or output in paths.values():
        raise ValueError("cannot replace a build input with the archive")
    if verify_only or output.is_file():
        try:
            return {"output": str(output), "reused": True, **verify(paths, output)}
        except (ValueError, zlib.error, struct.error):
            if verify_only:
                raise
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=output.parent, prefix="shaders-", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.writelines(encode(paths))
        result = verify(paths, temporary)
        os.replace(temporary, output)
        return {"output": str(output), "reused": False, **result}
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("build/shaders/manifest.json"))
    parser.add_argument("--output", type=Path, help="default: shaders.airpack beside manifest.json")
    parser.add_argument("--format", choices=("all", *EXTENSIONS), default="all", help="include one backend or both")
    parser.add_argument("--verify", action="store_true", help="compare an existing pack with every manifest output")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare_pack(args.manifest, args.output, target=args.format, verify_only=args.verify)))
        return 0
    except (OSError, ValueError, KeyError, TypeError, zlib.error, struct.error) as error:
        print(f"shader pack failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
