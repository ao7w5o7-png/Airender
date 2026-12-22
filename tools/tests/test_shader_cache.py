"""Run with python -I tools/tests/test_shader_cache.py after configuring a DXC build."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1] / "shader_cache.py"
SPEC = importlib.util.spec_from_file_location("shader_cache", TOOL)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


def find_compiler():
    configured = TOOL.parents[1] / "build/shaders/manifest.json"
    if os.environ.get("AIR_TEST_DXC"):
        return os.environ["AIR_TEST_DXC"]
    if configured.exists():
        return json.loads(configured.read_bytes())["compiler"]
    return shutil.which("dxc")


DXC = find_compiler()


@unittest.skipUnless(DXC and Path(DXC).is_file(), "configure with DXC or set AIR_TEST_DXC")
class ShaderCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="shader test ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source/Fill.hlsl"
        self.header = self.source.with_name("Choice.hlsli")
        self.leaf = self.source.parent / "nested/Leaf.h"
        self.unused = self.source.with_name("Unrelated.h")
        self.leaf.parent.mkdir(parents=True)
        self.leaf.write_text("#define VALUE 2u\n")
        self.unused.write_text("// unrelated\n")
        self.header.write_text('#if SELECT\n#include "nested/Leaf.h"\n#else\n#define VALUE 1u\n#endif\n')
        self.source.write_text('#include "Choice.hlsli"\nRWStructuredBuffer<uint> image : register(u0);\n'
                               '[numthreads(1, 1, 1)] void Main(uint3 id : SV_DispatchThreadID) '
                               '{ image[id.x] = VALUE; }\n')
        self.out = [self.root / "shaders/demo" / f"Fill{i}.cs.dxil" for i in range(2)]
        self.ids = ["demo/" + p.name for p in self.out]
        self.manifest = self.root / "shaders/manifest.json"
        self.manifest.parent.mkdir()
        self.table = {
            "compiler": DXC,
            "shaders": [
                {"name": "demo", "source": str(self.source), "format": "dxil", "output": str(output),
                 "args": ["-T", "cs_6_6", "-E", "Main", "-D", f"SELECT={i}", "-I", str(self.source.parent)],
                 "watch": [str(self.source), str(self.header), str(self.unused)]}
                for i, output in enumerate(self.out)
            ],
        }
        self.manifest.write_text(json.dumps(self.table))
        self.command = [sys.executable, "-I", str(TOOL), "--manifest", str(self.manifest), "--jobs", "1", "--json"]

    def run_tool(self, *args, success=True):
        run = subprocess.run(self.command + list(args), capture_output=True)
        self.assertEqual(run.returncode, 0 if success else 1, (run.stdout, run.stderr))
        report = json.loads(run.stdout)
        self.assertEqual(report["success"], success, report["log"])
        return report

    def test_actual_includes_rollback_and_force(self):
        first = self.run_tool("--feature", "demo")
        self.assertCountEqual(first["changed"], self.ids)
        self.assertEqual(first["watch"], [str(self.leaf)])
        original = self.out[1].read_bytes()
        stamp = self.out[0].stat().st_mtime_ns
        self.unused.write_text("syntactically broken but never included")
        self.header.touch()
        hit = self.run_tool()
        self.assertEqual((hit["hits"], hit["compiled"], hit["changed"]), (2, 0, []))
        self.assertEqual(self.out[0].stat().st_mtime_ns, stamp)
        self.header.write_text(self.header.read_text().replace("1u", "4u"))
        edited = self.run_tool()
        self.assertEqual(edited["changed"], self.ids[:1])
        self.assertEqual(edited["compiled"], 1)
        self.leaf.write_text("#define VALUE 3u\n")
        os.utime(self.leaf, (1_000_000, 1_000_000))
        self.assertEqual(self.run_tool()["changed"], self.ids[1:])
        self.assertNotEqual(self.out[1].read_bytes(), original)
        self.leaf.write_text("#define VALUE 2u\n")
        restored = self.run_tool("--shader", self.ids[1])
        self.assertEqual((restored["restored"], restored["compiled"]), (1, 0))
        self.assertEqual(self.out[1].read_bytes(), original)
        forced = self.run_tool("--force")
        self.assertEqual((forced["hits"], forced["compiled"], forced["changed"]), (0, 2, []))

    def test_failed_batch_and_repair(self):
        self.run_tool()
        old = [path.read_bytes() for path in self.out]
        self.header.write_text(self.header.read_text().replace("1u", "4u"))
        self.leaf.write_text("#error deliberate failure\n")
        failure = self.run_tool(success=False)
        self.assertIn("deliberate failure", failure["log"])
        self.assertIn(str(self.leaf), failure["watch"])
        self.assertEqual(failure["changed"], [])
        self.assertEqual([path.read_bytes() for path in self.out], old)
        self.leaf.write_text("#define VALUE 8u\n")
        self.assertCountEqual(self.run_tool()["changed"], self.ids)
        self.out[0].write_bytes(b"bad")
        self.out[1].unlink()
        self.assertEqual(self.run_tool()["restored"], 2)
        for obj in (self.root / "shader-cache/v1").glob("*.z"):
            obj.write_bytes(b"corrupt")
        repaired = self.run_tool()
        self.assertEqual((repaired["compiled"], repaired["changed"]), (2, []))
        self.assertEqual(self.run_tool()["hits"], 2)

    def test_new_header_compile_error_keeps_expanded_dependencies(self):
        self.run_tool()
        old = self.out[1].read_bytes()
        added = self.leaf.with_name("Added.hlsli")
        self.leaf.write_text('#include "Added.hlsli"\n')
        added.write_text("#define VALUE UNKNOWN_TOKEN\n")
        failure = self.run_tool(success=False)
        self.assertIn("UNKNOWN_TOKEN", failure["log"])
        self.assertCountEqual(failure["watch"], [str(self.leaf), str(added)])
        self.assertEqual(self.out[1].read_bytes(), old)
        added.write_text("#define VALUE 11u\n")
        self.assertEqual(self.run_tool()["changed"], self.ids[1:])

    def test_missing_include_watches_candidates_and_recovers_on_creation(self):
        extra = self.root / "extra include"
        extra.mkdir()
        self.table["shaders"][1]["args"].extend(["-I", str(extra)])
        self.manifest.write_text(json.dumps(self.table))
        self.run_tool()
        old = self.out[1].read_bytes()
        name = "more/Missing.h"
        self.leaf.write_text(f'#define HEADER "{name}"\n#include HEADER\n')
        failure = self.run_tool(success=False)
        self.assertIn(name, failure["log"])
        self.assertIn(str(self.leaf), failure["watch"])
        for root in (self.leaf.parent, self.source.parent, extra):
            self.assertIn(str(root / name), failure["watch"])
        self.assertEqual(self.out[1].read_bytes(), old)
        created = extra / name
        created.parent.mkdir()
        created.write_text("#define VALUE 9u\n")
        recovered = self.run_tool()
        self.assertEqual(recovered["changed"], self.ids[1:])
        self.assertCountEqual(recovered["watch"], [str(self.leaf), str(created)])
        self.assertEqual(self.run_tool()["hits"], 2)

    def test_shadowing_include_changes_search_order(self):
        preferred = self.root / "preferred"
        preferred.mkdir()
        fallback = self.root / "fallback"
        fallback.mkdir()
        (fallback / "Choice.hlsli").write_text("#define VALUE 10u\n")
        self.header.unlink()
        for shader in self.table["shaders"]:
            shader["args"].extend(["-I", str(preferred), "-I", str(fallback)])
        self.manifest.write_text(json.dumps(self.table))
        self.run_tool()
        old = self.out[0].read_bytes()
        override = preferred / "Choice.hlsli"
        override.write_text("#define VALUE 11u\n")
        edited = self.run_tool()
        self.assertEqual(edited["compiled"], 2)
        self.assertEqual(edited["watch"], [str(override)])
        self.assertNotEqual(self.out[0].read_bytes(), old)
        override.unlink()
        self.assertEqual(self.run_tool()["restored"], 2)
        self.assertEqual(self.out[0].read_bytes(), old)

    def test_old_inventory_is_migrated_without_running_dxc(self):
        self.run_tool()
        shader = dict(self.table["shaders"][0], compiler=DXC)
        cache = self.root / "shader-cache/v1"
        snapshot = CACHE.Snapshot()
        key, layout = snapshot.recipe(shader)
        index = cache / (key + ".json")
        records = CACHE.read_index(index)
        records[0]["layout"] = snapshot.layout(shader, legacy=True)
        self.assertNotEqual(records[0]["layout"], layout)
        index.write_bytes(CACHE.encode(dict(records=records, checksum=CACHE.digest(CACHE.encode(records)))))
        with patch.object(CACHE, "invoke", side_effect=AssertionError("unexpected DXC call")):
            CACHE.compile_one(shader, snapshot, cache, False)
            self.assertEqual(CACHE.read_index(index)[0]["layout"], layout)
            self.source.with_name("Another.hlsl").write_text(self.source.read_text())
            CACHE.compile_one(shader, CACHE.Snapshot(), cache, False)

    def test_save_during_new_include_discovery(self):
        shader = dict(self.table["shaders"][1], compiler=DXC)
        cache = self.root / "shader-cache/v1"
        cache.mkdir(parents=True)
        preprocess = CACHE.preprocess

        def edit_after_read(*args):
            expanded = preprocess(*args)
            self.leaf.write_text("#define VALUE 7u\n")
            return expanded

        with patch.object(CACHE, "preprocess", edit_after_read), self.assertRaisesRegex(RuntimeError, "input changed"):
            CACHE.compile_one(shader, CACHE.Snapshot(), cache, False)
        self.assertFalse(list(cache.glob("*.json")))
        self.assertEqual(self.run_tool()["compiled"], 2)

    def test_manifest_changes_and_concurrent_builds(self):
        with subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as other:
            first = self.run_tool()
            data, log = other.communicate(timeout=40)
            self.assertEqual(other.returncode, 0, (data, log))
            second = json.loads(data)
        self.assertEqual(first["compiled"] + second["compiled"], 2)
        self.assertCountEqual(first["changed"] + second["changed"], self.ids)
        self.table["python"] = sys.executable
        self.table["shaders"][1]["args"].append("-Od")
        self.manifest.write_text(json.dumps(self.table))
        self.assertEqual(self.run_tool()["compiled"], 1)
        self.assertTrue(self.run_tool("--shader", "demo/missing", success=False)["log"])

    def test_publish_rejects_stale_input_and_rolls_back_replace_error(self):
        self.run_tool()
        old = [path.read_bytes() for path in self.out]
        self.source.write_text(self.source.read_text().replace("= VALUE;", "= 5u;"))
        cache = self.root / "shader-cache/v1"
        original = self.manifest.read_bytes()
        snapshot = CACHE.Snapshot()
        batch = []
        for name, shader in zip(self.ids, self.table["shaders"]):
            batch.append(CACHE.compile_one(dict(shader, compiler=DXC, id=name), snapshot, cache, False))
        write = CACHE.atomic_write

        def fail_second(output, data):
            if output == self.out[1]:
                raise PermissionError("locked")
            write(output, data)

        with patch.object(CACHE, "atomic_write", fail_second), self.assertRaises(PermissionError):
            CACHE.publish(batch, self.manifest, original, cache)
        self.assertEqual([path.read_bytes() for path in self.out], old)
        self.leaf.write_text("#define VALUE 13u\n")
        with self.assertRaisesRegex(RuntimeError, "input changed"):
            CACHE.publish(batch, self.manifest, original, cache)
        self.assertEqual([path.read_bytes() for path in self.out], old)


if __name__ == "__main__":
    unittest.main()
