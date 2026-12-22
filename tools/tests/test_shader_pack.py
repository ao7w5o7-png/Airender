"""Shader archive tests with synthetic compiled containers, no compiler or device required."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shader_pack as pack


def dxil(payload: bytes) -> bytes:
    return b"DXBC" + bytes(20) + struct.pack("<II", 32 + len(payload), 0) + payload


class ShaderPackTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "manifest.json"
        self.output = self.root / "shaders.airpack"
        self.entries = []
        self.first = self.add("feature/One.cs.dxil", dxil(b"Example" * 1024))
        self.add("renderer/Two.lib.dxil", self.first.read_bytes())
        self.add("feature/One.cs.spv", b"\x03\x02\x23\x07" + bytes(256))
        self.save()

    def add(self, name, data):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        kind = "dxil" if path.suffix == ".dxil" else "spirv"
        self.entries.append({"name": path.parent.name, "format": kind, "output": str(path)})
        return path

    def save(self):
        self.manifest.write_text(json.dumps({"shaders": self.entries}), encoding="utf-8")

    def test_complete_deduplicated_and_reproducible(self):
        first = pack.prepare_pack(self.manifest)
        self.assertEqual(first["variants"], 3)
        self.assertEqual(first["unique"], 2)
        self.assertLess(first["packedBytes"], first["inputBytes"])
        original = self.output.read_bytes()
        self.assertNotIn(str(self.root).encode(), original)
        stamp = self.output.stat().st_mtime_ns
        self.entries.reverse()
        self.save()
        self.assertTrue(pack.prepare_pack(self.manifest)["reused"])
        self.assertEqual(stamp, self.output.stat().st_mtime_ns)
        rebuilt = self.root / "separate" / "shaders.airpack"
        pack.prepare_pack(self.manifest, rebuilt)
        self.assertEqual(original, rebuilt.read_bytes())

    def test_one_backend(self):
        for kind, count in (("dxil", 2), ("spirv", 1)):
            result = pack.prepare_pack(self.manifest, target=kind)
            self.assertEqual(result["variants"], count)
            self.assertEqual(result["unique"], 1)
            self.assertTrue(pack.prepare_pack(self.manifest, target=kind, verify_only=True)["reused"])
        with self.assertRaises(ValueError):
            pack.prepare_pack(self.manifest, verify_only=True)

    def test_changed_shader_and_broken_inputs(self):
        pack.prepare_pack(self.manifest)
        self.first.write_bytes(dxil(b"Changed" * 1024))
        with self.assertRaises(ValueError):
            pack.prepare_pack(self.manifest, verify_only=True)
        result = pack.prepare_pack(self.manifest)
        self.assertEqual(result["unique"], 3)
        previous = self.output.read_bytes()
        self.first.write_bytes(b"DXBC" + bytes(40))
        with self.assertRaises(ValueError):
            pack.prepare_pack(self.manifest)
        self.first.unlink()
        with self.assertRaises(FileNotFoundError):
            pack.prepare_pack(self.manifest)
        self.assertEqual(previous, self.output.read_bytes())
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_corruption_is_detected_and_repaired(self):
        pack.prepare_pack(self.manifest)
        original = self.output.read_bytes()
        corruptions = [original[:-1]]
        for i in (0, pack.HEADER.size, len(original) - 1):
            damaged = bytearray(original)
            damaged[i] ^= 0x80
            corruptions.append(damaged)
        for bad in corruptions:
            self.output.write_bytes(bad)
            with self.assertRaises((ValueError, zlib.error, struct.error)):
                pack.prepare_pack(self.manifest, verify_only=True)
            self.assertFalse(pack.prepare_pack(self.manifest)["reused"])
            self.assertEqual(original, self.output.read_bytes())

    def test_bad_manifest(self):
        good = self.entries[0]
        for entries in ([], [good, good], [{**good, "name": ".."}], [{**good, "format": "spirv"}]):
            self.entries = entries
            self.save()
            with self.assertRaises(ValueError):
                pack.prepare_pack(self.manifest)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
