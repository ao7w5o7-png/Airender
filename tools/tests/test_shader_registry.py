"""Isolated discovery and hot registration tests with real DXC when available."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import shader_cache as cache
from shader_registry import Registration, shader_id, target
sys.path.pop(0)

MANIFEST = TOOLS.parent / "build/shaders/manifest.json"
DXC = os.environ.get("AIR_TEST_DXC") or (
    json.loads(MANIFEST.read_bytes())["compiler"] if MANIFEST.exists() else shutil.which("dxc"))
COMPUTE = """RWStructuredBuffer<uint> image : register(u0);
[numthreads(1, 1, 1)] void Main(uint3 id : SV_DispatchThreadID) { image[id.x] = 7u; }
"""
PIXEL = "// air-shader-target: ps_6_6\nfloat4 Main() : SV_Target { return 1; }\n"


class RegistryFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="shader registry ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.sources = self.root / "new group"
        self.out = self.root / "shaders"
        self.out.mkdir()
        self.manifest = self.out / "manifest.json"
        self.table = dict(compiler=DXC or "dxc", shaders=[], registry=[
            dict(name=name, directory=folder.as_posix(), includeDirs=[folder.as_posix()])
            for name, folder in (("demo", self.sources), ("extra", self.root / "extra"))
        ])
        self.manifest.write_text(json.dumps(self.table))

    def entries(self):
        return {shader_id(e): e for e in json.loads(self.manifest.read_bytes())["shaders"]}


class RegistryTests(RegistryFixture):
    def test_stages_preview_and_backend_rules(self):
        self.sources.mkdir()
        self.table["profiles"] = dict(
            common=["-HV", "2021"], dxil=["-Zi"], spirv=["-spirv"], previewCompiler="preview",
            preview=["-enable-16bit-types"], previewDxil=["-Od"], previewInclude=str(self.root / "inc"))
        for stem, body in {
            "Ray": '[shader("raygeneration")]',
            "Mesh": '[outputtopology("triangle")] [numthreads(1,1,1)]',
            "Compute": "// [shader(...)]\n" + COMPUTE,
            "NoSpv": "// air-shader-dxil-only\n" + COMPUTE,
            "Pixel": PIXEL,
            "Vertex": "// air-shader-target: vs_6_6",
            "Task": "// air-shader-target: as_6_6",
            "Tensor": "// air-shader-target: cs_6_10",
        }.items():
            (self.sources / f"{stem}.hlsl").write_text(body)

        def discover():
            return {shader_id(e): e for e in Registration(self.table, self.out).discover()}

        entries = discover()
        self.assertEqual(len(entries), 10)
        self.assertCountEqual([key for key in entries if key.endswith(".spv")],
                              ["demo/Compute.cs.spv", "demo/Ray.lib.spv"])
        self.assertEqual(entries["demo/Compute.cs.spv"]["args"][-1], "-spirv")
        self.assertIn("-enable-payload-qualifiers", entries["demo/Ray.lib.dxil"]["args"])
        self.assertNotIn("-E", entries["demo/Ray.lib.dxil"]["args"])
        preview = entries["demo/Tensor.cs.dxil"]
        self.assertEqual(preview["compiler"], "preview")
        self.assertIn("-enable-16bit-types", preview["args"])
        self.assertEqual(preview["args"][-1], "-Od")
        del self.table["profiles"]["previewCompiler"]
        self.assertNotIn("demo/Tensor.cs.dxil", discover())
        self.assertEqual(target("stage", "[ outputtopology ( foo ) ] [numthreads(1,1,1)]"), "ms_6_6")
        for bad in ("// air-shader-target: xx_6_6\n" + COMPUTE, PIXEL + PIXEL, "// [numthreads(1,1,1)]"):
            with self.assertRaises(ValueError):
                target("invalid.hlsl", bad)

    def test_configure_fills_a_fresh_manifest_and_retains_last_good_records(self):
        config = self.root / "registry.json"
        config.write_text(json.dumps(self.table))
        locks = self.root / "locks"
        locks.mkdir()
        self.manifest.unlink()
        self.sources.mkdir()
        source = self.sources / "First.hlsl"
        source.write_text(COMPUTE)
        cache.configure(self.manifest, config, locks)
        self.assertEqual(list(self.entries()), ["demo/First.cs.dxil"])
        original = self.manifest.stat().st_mtime_ns
        source.write_text(PIXEL)
        cache.configure(self.manifest, config, locks)
        self.assertEqual(self.manifest.stat().st_mtime_ns, original)
        self.assertEqual(list(self.entries()), ["demo/First.cs.dxil"])


@unittest.skipUnless(DXC and Path(DXC).is_file(), "configure with DXC or set AIR_TEST_DXC")
class LiveRegistryTests(RegistryFixture):
    def build(self, feature=None):
        report = {}
        cache.build(argparse.Namespace(manifest=self.manifest, configure=None, shader=[], feature=feature,
                                       jobs=1, force=False), report)
        return report

    def failure(self):
        result = subprocess.run(self.command(), capture_output=True)
        self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
        report = json.loads(result.stdout)
        self.assertFalse(report["success"])
        self.assertFalse(report["registryChanged"])
        self.assertEqual(report["changed"], [])
        self.assertEqual(report["removed"], [])
        return report

    def command(self):
        return [sys.executable, "-I", str(TOOLS / "shader_cache.py"), "--manifest", str(self.manifest), "--json"]

    def test_first_add_profile_change_rename_and_last_delete(self):
        self.assertFalse(self.build()["registryChanged"])
        source = self.sources / "nested/First.hlsl"
        source.parent.mkdir(parents=True)
        source.write_text(COMPUTE)
        first = self.build()
        self.assertTrue(first["registryChanged"])
        self.assertEqual(first["changed"], ["demo/First.cs.dxil"])
        old = self.out / "demo/First.cs.dxil"
        old_bytes = old.read_bytes()
        source.write_text("// air-shader-target: cs_6_7\n" + COMPUTE)
        self.assertEqual(self.build()["compiled"], 1)
        self.assertEqual(self.entries()["demo/First.cs.dxil"]["args"][1], "cs_6_7")
        source.write_text(PIXEL)
        pixel = self.build()
        self.assertEqual(pixel["removed"], ["demo/First.cs.dxil"])
        self.assertFalse(old.exists())
        renamed = source.rename(source.with_name("Other.hlsl"))
        self.assertEqual(self.build()["changed"], ["demo/Other.ps.dxil"])
        # A new registration counts as an addition even if a loose file matches.
        old.write_bytes(old_bytes)
        source.write_text(COMPUTE)
        self.assertEqual(self.build()["changed"], ["demo/First.cs.dxil"])
        private = self.out / "demo/NotManaged.cs.dxil"
        private.write_bytes(b"private")
        renamed.unlink()
        source.unlink()
        removed = self.build()
        self.assertEqual(removed["removed"], ["demo/First.cs.dxil", "demo/Other.ps.dxil"])
        self.assertEqual(self.entries(), {})
        self.assertEqual(private.read_bytes(), b"private")
        self.assertFalse(old.exists())

    def test_addition_does_not_preprocess_existing_jobs(self):
        self.sources.mkdir()
        source = self.sources / "Existing.hlsl"
        source.write_text(COMPUTE)
        self.build()
        added = self.sources / "Added.hlsl"
        added.write_text(COMPUTE)
        with patch.object(cache, "invoke", wraps=cache.invoke) as dxc:
            self.assertEqual(self.build()["hits"], 1)
            self.assertEqual({call.args[0]["source"] for call in dxc.call_args_list}, {added.as_posix()})
        added.unlink()
        with patch.object(cache, "invoke", side_effect=AssertionError("unwanted DXC")):
            self.assertEqual(self.build()["hits"], 1)

    def test_concurrent_stage_change_rejects_stale_batch(self):
        self.sources.mkdir()
        source = self.sources / "First.hlsl"
        source.write_text(COMPUTE)
        merge = Registration.merge

        def change_profile(*args):
            source.write_text(PIXEL)
            return merge(*args)

        with patch.object(Registration, "merge", change_profile), self.assertRaisesRegex(RuntimeError, "sources changed"):
            self.build()
        self.assertFalse((self.out / "demo/First.cs.dxil").exists())
        self.assertEqual(self.entries(), {})
        self.assertEqual(self.build()["changed"], ["demo/First.ps.dxil"])

    def test_diagnostics_and_rollback_on_manifest_replace_failure(self):
        self.sources.mkdir()
        source = self.sources / "A.hlsl"
        source.write_text(COMPUTE)
        self.build()
        before = self.manifest.read_bytes()
        old = self.out / "demo/A.cs.dxil"
        data = old.read_bytes()
        conflict = self.sources / "folder/a.hlsl"
        conflict.parent.mkdir()
        conflict.write_text(COMPUTE)
        self.assertIn("duplicate", self.failure()["log"])
        conflict.unlink()
        source.unlink()
        new = self.sources / "B.hlsl"
        for invalid in ("missing stage", COMPUTE.replace("7u", "NO_SUCH_VALUE")):
            new.write_text(invalid)
            self.assertIn(str(new), self.failure()["watch"])
            self.assertEqual(self.manifest.read_bytes(), before)
            self.assertEqual(old.read_bytes(), data)
        new.write_text(COMPUTE)
        write = cache.atomic_write

        def fail_manifest(path, content):
            if path == self.manifest:
                raise PermissionError("locked")
            write(path, content)

        with patch.object(cache, "atomic_write", fail_manifest), self.assertRaises(PermissionError):
            self.build()
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual(old.read_bytes(), data)
        self.assertFalse((self.out / "demo/B.cs.dxil").exists())

    def test_concurrent_group_registration_and_stale_path_guard(self):
        for item in self.table["registry"]:
            folder = Path(item["directory"])
            folder.mkdir()
            (folder / "First.hlsl").write_text(COMPUTE)
        with subprocess.Popen(self.command() + ["--feature", "demo"], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as other:
            self.build("extra")
            output, error = other.communicate(timeout=45)
            self.assertEqual(other.returncode, 0, (output, error))
        self.assertCountEqual(self.entries(), ["demo/First.cs.dxil", "extra/First.cs.dxil"])
        external = self.root / "First.cs.dxil"
        external.write_bytes(b"external")
        table = json.loads(self.manifest.read_bytes())
        table["shaders"][0]["output"] = external.as_posix()
        self.manifest.write_text(json.dumps(table))
        (self.sources / "First.hlsl").unlink()
        self.assertIn("refusing", self.failure()["log"])
        self.assertEqual(external.read_bytes(), b"external")


if __name__ == "__main__":
    unittest.main()
