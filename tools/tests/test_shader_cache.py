"""Run with python -I tools/tests/test_shader_cache.py after configuring a DXC build."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1] / "shader_cache.py"
SPEC = importlib.util.spec_from_file_location("shader_cache", TOOL)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


def find_compiler():
    if os.environ.get("AIR_TEST_DXC"):
        return os.environ["AIR_TEST_DXC"]
    configured = sorted(TOOL.parents[1].glob("build*/shaders/manifest.json"))
    # Not what lies in the PATH: it may be too old for the build's profiles.
    return json.loads(configured[0].read_bytes())["compiler"] if configured else None


DXC = find_compiler()


class AtomicWriteTests(unittest.TestCase):
    def test_refused_replacement_stops_at_deadline_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "shader.dxil"
            output.write_bytes(b"old")
            with patch.object(CACHE.os, "replace", side_effect=PermissionError("locked")) as replace, \
                    patch.object(CACHE.time, "monotonic", side_effect=[0, CACHE.ATOMIC_WRITE_TIMEOUT_SECONDS]), \
                    patch.object(CACHE.time, "sleep") as sleep, self.assertRaises(PermissionError) as failure:
                CACHE.atomic_write(output, b"new")
            self.assertIn(str(output), str(failure.exception))
            self.assertIn("replacement refused", str(failure.exception))
            self.assertEqual(replace.call_count, 2)
            sleep.assert_called_once_with(CACHE.ATOMIC_WRITE_RETRY_SECONDS)
            self.assertEqual(output.read_bytes(), b"old")
            self.assertEqual(list(Path(folder).iterdir()), [output])

    def test_a_refusal_that_took_long_is_tried_again(self):
        clock, tries = [0.0], []

        def replace(source, target):
            tries.append(target)
            if len(tries) == 1:  # a scanner holds the first attempt itself for longer than all the time there is
                clock[0] += 2 * CACHE.ATOMIC_WRITE_TIMEOUT_SECONDS
                raise PermissionError("locked")
            Path(target).write_bytes(Path(source).read_bytes())

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "shader.dxil"
            with patch.object(CACHE.os, "replace", side_effect=replace), \
                    patch.object(CACHE.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(CACHE.time, "sleep"):
                CACHE.atomic_write(output, b"new")
            self.assertEqual(output.read_bytes(), b"new")
            self.assertEqual(len(tries), 2)

    def test_other_io_errors_fail_without_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "shader.dxil"
            with patch.object(CACHE.os, "replace", side_effect=OSError("disk full")) as replace, \
                    patch.object(CACHE.time, "sleep") as sleep, self.assertRaisesRegex(OSError, "disk full"):
                CACHE.atomic_write(output, b"new")
            replace.assert_called_once()
            sleep.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])


class PortableKeyTests(unittest.TestCase):
    def test_air_shader_check_preserves_shared_cache_configuration(self):
        spec = importlib.util.spec_from_file_location("air_shader_test", TOOL.with_name("air.py"))
        air = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(air)
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder)
            (build / "shaders").mkdir()
            settings = dict(cacheDir=str(build / "shared"), sourceRoot=str(build / "source"),
                            depsRoot=str(build / "sdk"))
            table = dict(settings, compiler="dxc", python=sys.executable, cacheTool=str(TOOL),
                         registry=[], shaders=[])
            (build / "shaders/manifest.json").write_text(json.dumps(table))
            entries = [dict(name="demo", output=str(build / "shaders/Fill.cs.dxil"))]
            captured = []
            def check_manifest(name, command):
                captured.append(json.loads(Path(command[command.index("--manifest") + 1]).read_bytes()))
                return True
            with patch.object(air, "configure", return_value=True), \
                    patch.object(air, "build_dir", return_value=build), \
                    patch.object(CACHE.Registration, "discover", return_value=entries), \
                    patch.object(air, "run_step", side_effect=check_manifest):
                self.assertTrue(air.compile_shaders("debug", "Fill"))
            self.assertEqual(len(captured), 1)
            self.assertEqual({k: captured[0][k] for k in settings}, settings)
            self.assertNotIn("registry", captured[0])

    def test_symbol_names_cannot_escape_the_pdb_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            shader = dict(args=["-Fd", folder + os.sep])
            for name in ("../bad.pdb", "symbols.pdb"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "invalid shader PDB name"):
                    CACHE.restore_artifact(shader, CACHE.artifact(b"bytecode", {name: b"symbols"}))

    def test_missing_pdb_does_not_publish_an_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            compiler = root / "dxc"
            compiler.write_bytes(b"compiler")
            source = root / "Fill.hlsl"
            source.write_text("// shader\n")
            shader = dict(compiler=str(compiler), source=str(source), output=str(root / "Fill.cs.dxil"),
                          format="dxil", args=["-Zi", "-Fd", str(root / "symbols") + os.sep])
            def compile_without_symbols(shader, extra):
                Path(extra[-1]).write_bytes(b"bytecode")
                return ""
            with patch.object(CACHE, "preprocess", return_value=b"// shader\n"), \
                    patch.object(CACHE, "invoke", side_effect=compile_without_symbols), \
                    self.assertRaisesRegex(RuntimeError, "DXC produced no PDB"):
                CACHE.compile_one(shader, CACHE.Snapshot(), root, False)
            self.assertFalse(list(root.glob("*.z")))
            self.assertFalse(list(root.glob("*.json")))

    def test_only_directive_paths_are_relocated(self):
        shader = dict(sourceRoot="/checkout", depsRoot="/checkout/.deps")
        self.assertEqual(CACHE.portable_path(shader, "/checkout/.deps/sdk/Header.h"), "deps/sdk/Header.h")
        self.assertEqual(CACHE.portable_path(shader, "/checkout/src/Header.h"), "source/src/Header.h")
        self.assertEqual(CACHE.portable_path(shader, "/external/Header.h"), "/external/Header.h")
        self.assertEqual(CACHE.portable_path(shader, "/checkout/../external/Header.h"), "/external/Header.h")
        expanded = b'#line 2 "/checkout/src/Header.h"\nconst char *file = "/checkout/src/Header.h";\n'
        self.assertEqual(CACHE.portable_expansion(shader, expanded),
                         b'#line 2 "source/src/Header.h"\nconst char *file = "/checkout/src/Header.h";\n')

    def test_compiler_identity_uses_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            compilers = [root / name / "dxc" for name in ("first", "second")]
            for compiler in compilers:
                compiler.parent.mkdir()
                compiler.write_bytes(b"compiler version one")
            shader = dict(compiler=str(compilers[0]), source="/first/src/Fill.hlsl", sourceRoot="/first",
                          format="dxil", args=["-I", "/first/include", "-Fd", "/first/build/pdb/"])
            other = dict(shader, compiler=str(compilers[1]), source="/second/src/Fill.hlsl", sourceRoot="/second",
                         args=["-I", "/second/include", "-Fd", "/second/other-build/pdb/"])
            self.assertEqual(CACHE.Snapshot().content_recipe(shader), CACHE.Snapshot().content_recipe(other))
            compilers[1].write_bytes(b"compiler version two")
            self.assertNotEqual(CACHE.Snapshot().content_recipe(shader), CACHE.Snapshot().content_recipe(other))


FRONT = """; ModuleID = 'Fill.hlsl'
source_filename = "Fill.hlsl"
%struct.Hit = type { float, <3 x float> }
%struct.ForOthers = type { float }
@"\\01?kTable@@3QBMB" = internal constant [2 x float] [float 1.0, float 2.0], align 4
@kForOthers = internal constant float 3.0, align 4
; Function Attrs: nounwind
define internal float @"\\01?Used@@YAMM@Z"(float %x) #0 {
  %1 = load float, float* getelementptr ([2 x float], [2 x float]* @"\\01?kTable@@3QBMB", i32 0, i32 1), !tbaa !7
  ret float %1
}

define internal float @"\\01?ForOthers@@YAMM@Z"(%struct.ForOthers* %f) #1 {
  %1 = load float, float* @kForOthers, !tbaa !7
  call void @others(float %1)
  ret float %1
}

define void @Main() #1 {
  %1 = alloca %struct.Hit, !dx.temp !4
  call void @first(%struct.Hit* %1)
  %2 = call float @"\\01?Used@@YAMM@Z"(float 4.0) #0
  call void @second(float %2)
  ret void
}

declare void @first(%struct.Hit*) #0
declare void @second(float) #0
declare void @others(float) #0
attributes #0 = { nounwind readnone }
attributes #1 = { nounwind }
!dx.typeAnnotations = !{!2, !3}
!dx.fnprops = !{!5, !6}
!2 = !{i32 0, %struct.Hit undef, !9, %struct.ForOthers undef, !10}
!3 = !{i32 1, float (float)* @"\\01?Used@@YAMM@Z", !4, float (%struct.ForOthers*)* @"\\01?ForOthers@@YAMM@Z", !10, void ()* @Main, !4}
!4 = !{}
!5 = !{void ()* @Main, i32 7}
!6 = !{void ()* @Miss, i32 11}
!7 = !{!8, !8, i64 0}
!8 = !{!"float"}
!9 = !{i32 16, !"position"}
!10 = !{i32 4, !"for others"}
"""


class SameProgramTests(unittest.TestCase):
    def test_a_key_follows_what_the_program_uses(self):
        """Not what its headers have for others, nor the numbers and the order that DXC gave things this time."""
        key = CACHE.lean(FRONT)
        self.assertNotIn("Others", key)
        for old, new in (("kForOthers = internal constant float 3.0", "kForOthers = internal constant float 4.0"),
                         ("%struct.ForOthers = type { float }\n", "%struct.ForOthers = type { float }\n%struct.New = type {}\n"),
                         ("!7", "!70"), ("!{!5, !6}", "{!6, !5}"), ("#1", "#5"), ("for others", "for nobody"),
                         ("declare void @first(%struct.Hit*) #0\ndeclare void @second(float) #0\n",
                          "declare void @second(float) #0\ndeclare void @first(%struct.Hit*) #0\n")):
            self.assertIn(old, FRONT)
            self.assertEqual(CACHE.lean(FRONT.replace(old, new)), key, old)
        for old, new in (("float 2.0]", "float 2.5]"), ("float 4.0)", "float 5.0)"), ("position", "normal"),
                         ("float, <3 x float>", "float, <4 x float>"), ("i32 7}", "i32 8}"), ('!"float"', '!"int"'),
                         ("nounwind readnone", "nounwind"), ("float 0, i32 1)", "float 0, i32 0)")):
            self.assertIn(old.replace("float 0, i32 1)", "i32 0, i32 1)"), FRONT)
            changed = FRONT.replace(old.replace("float 0, i32 1)", "i32 0, i32 1)"), new.replace("float 0,", "i32 0,"))
            self.assertNotEqual(CACHE.lean(changed), key, old)

    def test_annotations_of_a_form_unknown_here_all_count(self):
        other = FRONT.replace("%struct.ForOthers undef, !10}", "%struct.ForOthers undef, !10, !11}") + "!11 = !{i32 5}\n"
        self.assertNotEqual(CACHE.lean(other), CACHE.lean(FRONT))
        self.assertNotEqual(CACHE.lean(other), CACHE.lean(other.replace("i32 5", "i32 6")))
        self.assertNotEqual(CACHE.lean(other), CACHE.lean(other.replace("for others", "for nobody")))

    def test_the_longest_compile_starts_first(self):
        shaders = [dict(id=name) for name in ("a/Short.cs.dxil", "a/Long.cs.dxil", "a/New.lib.dxil", "a/New.cs.dxil")]
        order = CACHE.in_order(shaders, {"a/Short.cs.dxil": 0.4, "a/Long.cs.dxil": 97.0})
        self.assertEqual([s["id"] for s in order], ["a/New.lib.dxil", "a/Long.cs.dxil", "a/Short.cs.dxil", "a/New.cs.dxil"])

    def test_who_needs_what_another_tree_compiles_waits_for_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root, compiled, started = Path(folder), [], threading.Event()

            def invoke(shader, extra):
                compiled.append(shader["output"])
                started.set()
                time.sleep(0.3)
                Path(extra[-1]).write_bytes(b"bytecode")
                return ""

            def tree(name):
                scratch = root / name
                scratch.mkdir()
                shader = dict(source="Fill.hlsl", output=str(root / name / "Fill.cs.dxil"), args=[])
                return CACHE.compile_object(shader, root, "0" * 64, scratch, False, lambda: None)

            with patch.object(CACHE, "invoke", side_effect=invoke), ThreadPoolExecutor(2) as pool:
                first = pool.submit(tree, "first")
                self.assertTrue(started.wait(10))
                second = pool.submit(tree, "second")
                self.assertEqual((first.result()[1], second.result()[1]), (True, False))
                self.assertEqual(first.result()[0], second.result()[0])
            self.assertEqual(len(compiled), 1)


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

    def second_tree(self, debug):
        deps = self.root / "sdk"
        deps.mkdir()
        (deps / "Common.hlsli").write_text("#define EXTRA 0u\n")
        self.source.write_text('#include "Common.hlsli"\n' + self.source.read_text().replace("= VALUE;", "= VALUE + EXTRA;"))
        self.table.update(sourceRoot=str(self.root / "source"), depsRoot=str(deps),
                          cacheDir=str(self.root / "shared cache"))
        for shader in self.table["shaders"]:
            shader["args"].extend(["-I", str(deps), *debug])
        self.manifest.write_text(json.dumps(self.table))
        other = self.root / "different tree"
        shutil.copytree(self.source.parent, other / "source")
        shutil.copytree(deps, other / "sdk")
        table = json.loads(json.dumps(self.table).replace(str(self.root).replace("\\", "\\\\"),
                                                        str(other).replace("\\", "\\\\")))
        table["cacheDir"] = self.table["cacheDir"]
        manifest = other / "shaders/manifest.json"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(table))
        return other, manifest, table

    def test_two_trees_share_objects_and_preserve_local_dependencies(self):
        other, manifest, table = self.second_tree([])
        first = self.run_tool()
        self.assertEqual(first["compiled"], 2)
        command = [sys.executable, "-I", str(TOOL), "--manifest", str(manifest), "--json"]
        def run(*args):
            process = subprocess.run(command + list(args), capture_output=True)
            self.assertEqual(process.returncode, 0, process.stderr or process.stdout)
            return json.loads(process.stdout)
        self.assertEqual((run()["compiled"], run()["hits"]), (0, 2))
        copied = [Path(s["output"]) for s in table["shaders"]]
        self.assertEqual([p.read_bytes() for p in self.out], [p.read_bytes() for p in copied])
        self.assertEqual(run("--force")["compiled"], 2)
        self.assertEqual([p.read_bytes() for p in self.out], [p.read_bytes() for p in copied])
        (other / "source/nested/Leaf.h").write_text("#define VALUE 13u\n")
        edited = run()
        self.assertEqual((edited["compiled"], edited["changed"]), (1, self.ids[1:]))
        self.assertEqual(self.run_tool()["compiled"], 0)
        self.assertEqual(self.run_tool()["hits"], 2)

    def test_cross_tree_pdb_is_restored_with_bytecode(self):
        other, manifest, table = self.second_tree(["-Zi", "-Qstrip_debug", "-Fd", str(self.root / "shaders/pdb") + os.sep])
        self.run_tool()
        command = [sys.executable, "-I", str(TOOL), "--manifest", str(manifest), "--json"]
        run = subprocess.run(command, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertEqual(json.loads(run.stdout)["compiled"], 0)
        original = {p.name: p.read_bytes() for p in (self.root / "shaders/pdb").glob("*.pdb")}
        restored = {p.name: p.read_bytes() for p in (other / "shaders/pdb").glob("*.pdb")}
        self.assertTrue(original)
        self.assertEqual(original, restored)
        for path in (other / "shaders/pdb").glob("*.pdb"):
            path.unlink()
        self.assertEqual(json.loads(subprocess.check_output(command))["compiled"], 0)
        self.assertEqual(original, {p.name: p.read_bytes() for p in (other / "shaders/pdb").glob("*.pdb")})

    def test_cross_tree_embedded_debug_retains_producing_sources(self):
        other, manifest, table = self.second_tree(["-Zi", "-Qembed_debug"])
        self.run_tool()
        command = [sys.executable, "-I", str(TOOL), "--manifest", str(manifest), "--json"]
        result = json.loads(subprocess.check_output(command))
        self.assertEqual((result["compiled"], result["hits"]), (0, 2))
        for first, second in zip(self.out, table["shaders"]):
            self.assertEqual(first.read_bytes(), Path(second["output"]).read_bytes())

    def test_cross_tree_spirv(self):
        other, manifest, table = self.second_tree(["-spirv", "-fspv-target-env=vulkan1.3"])
        for source_table, path in ((self.table, self.manifest), (table, manifest)):
            for shader in source_table["shaders"]:
                shader["format"] = "spirv"
            path.write_text(json.dumps(source_table))
        self.run_tool()
        command = [sys.executable, "-I", str(TOOL), "--manifest", str(manifest), "--json"]
        self.assertEqual(json.loads(subprocess.check_output(command))["compiled"], 0)
        self.assertEqual(json.loads(subprocess.check_output(command + ["--force"]))["compiled"], 2)
        for first, second in zip(self.out, table["shaders"]):
            self.assertEqual(first.read_bytes(), Path(second["output"]).read_bytes())

    def test_concurrent_trees_publish_complete_artifacts(self):
        other, manifest, table = self.second_tree(["-Zi", "-Qstrip_debug", "-Fd", str(self.root / "shaders/pdb") + os.sep])
        command = [sys.executable, "-I", str(TOOL), "--manifest", str(manifest), "--json"]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            self.run_tool()
            output, error = process.communicate(timeout=40)
            self.assertEqual(process.returncode, 0, (output, error))
        for shader in table["shaders"]:
            self.assertTrue(Path(shader["output"]).read_bytes())
        self.assertEqual(self.run_tool()["hits"], 2)
        self.assertEqual(json.loads(subprocess.check_output(command))["hits"], 2)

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

    def test_an_edit_a_shader_does_not_use_compiles_nothing(self):
        """A comment in a header of the path tracer compiled every one of its kernels again, two for eight minutes."""
        first = self.run_tool()
        self.assertEqual(first["compiled"], 2)
        self.assertEqual(set(json.loads((self.root / "shader-cache/v1/seconds.json").read_bytes())), set(self.ids))
        self.header.write_text("// a word more\n\nuint ForOthers(uint x) { return x * 7u; }\n" + self.header.read_text())
        edited = self.run_tool()
        self.assertEqual((edited["compiled"], edited["hits"], edited["changed"]), (0, 2, []))
        self.assertEqual(self.run_tool()["hits"], 2)
        self.header.write_text(self.header.read_text().replace("#define VALUE 1u", "#define VALUE ForOthers(1u)"))
        used = self.run_tool()
        self.assertEqual((used["compiled"], used["changed"]), (1, self.ids[:1]))

    def key_of(self, text, profile="lib_6_7", between=lambda: None, macros=()):
        """`program_key` of a source, or None; `between` runs after its text was expanded."""
        self.source.write_text(text)
        shader = dict(compiler=DXC, source=str(self.source), format="dxil", output="Fill.dxil",
                      args=["-T", profile, "-E", "Main" if profile[:3] != "lib" else "", *macros])
        scratch = self.root / "scratch"
        scratch.mkdir(exist_ok=True)
        expanded = CACHE.preprocess(shader, scratch)
        between()
        return CACHE.program_key(shader, CACHE.Snapshot(), expanded, scratch)

    def test_what_the_front_end_is_silent_about_still_counts(self):
        """Found by a reviewer in DXC's sources: who may read and write a payload's fields stands in none of its
        code, and neither does a wave size. An edit of those alone would have kept the older program."""
        payload = ("struct [raypayload] Load\n{\n    float t : read(caller) : write(caller, miss);\n"
                   "    float u : read(caller) : write(caller, miss);\n};\n"
                   '[shader("miss")] void Miss(inout Load load) { load.t = 1.0f; load.u = 2.0f; }\n')
        key = self.key_of(payload)
        self.assertTrue(key)
        self.assertEqual(self.key_of("// a word\n" + payload), key)
        self.assertNotEqual(self.key_of(payload.replace("u : read(caller)", "u : read(caller, anyhit)")), key)
        method = payload.replace("miss);\n    float u", "miss);\n    float Twice() { return 2.0f * t; }\n    float u")
        self.assertNotEqual(self.key_of(method), None)
        self.assertNotEqual(self.key_of(method.replace("u : read(caller)", "u : read(caller, anyhit)")), self.key_of(method))
        fill = ("RWStructuredBuffer<uint> image : register(u0);\n[numthreads(8, 1, 1)]{0}\n"
                "void Main(uint3 id : SV_DispatchThreadID) {{ image[id.x] = WaveGetLaneCount(); }}\n")
        self.assertTrue(self.key_of(fill.format(""), "cs_6_6"))
        for attribute in ("[WaveSize(32)]", " [WaveSize(32)]", "\n[ WaveSize(16) ]", '\n[RootSignature("UAV(u0)")]'):
            self.assertIsNone(self.key_of(fill.format(attribute), "cs_6_6"), attribute)

    def test_an_attribute_nobody_has_looked_at_is_not_told(self):
        for text in (b"[numthreads(1, 1, 1)] [new] void Main() {}", b"[new(1)]\n[numthreads(1, 1, 1)]\nvoid Main() {}",
                     b"float x;\n#line 3 \"a.hlsl\"\n  [ new ] void F();", b"} [new(k[0])] void F();", b"[[new]] int x;",
                     b"struct [new] S {};", b"class [new] S {};", b"template<int N> [new] void F();",
                     b"void F() { for (;;) [fastopt] for (;;) {} }"):
            self.assertFalse(CACHE.told(text), text)
        for text in (b"void F() { a[i][j] = b[new] + f(x)[i]; }",
                     b"[shader(\"miss\")] void F() { [loop] for (;;) { [branch] if (x) y = z[w]; else [flatten] if (a) b; } }"):
            self.assertTrue(CACHE.told(text), text)

    def test_the_engines_own_shaders_are_told(self):
        """One attribute that all of them have, and that nobody has added to `SHOWN`, would turn the lookup off."""
        shaders = list((TOOL.parent.parent / "src").rglob("*.hlsl"))
        told = [CACHE.told(re.sub(rb"//[^\n]*|/\*.*?\*/", b"", path.read_bytes(), flags=re.DOTALL)) for path in shaders]
        self.assertGreater(sum(told), .9 * len(shaders))
        self.assertGreater(len(shaders), 50)
        self.assertTrue(CACHE.told(b"[[vk::push_constant]] ConstantBuffer<Push> gPush : register(b0);"))

    def test_attributes_taken_for_shown_are(self):
        body = ("RWStructuredBuffer<uint> image : register(u0);\n[numthreads(8, 1, 1)]\n"
                "void Main(uint3 id : SV_DispatchThreadID)\n{\n    uint sum = 0u;\n"
                "    [loop] for (uint i = 0u; i < 4u; ++i) { sum += image[i]; }\n"
                "    [branch] if (sum > 3u) { sum += image[sum]; }\n    image[id.x] = sum;\n}\n")
        key = self.key_of(body, "cs_6_6")
        self.assertTrue(key)
        for old, new in (("8, 1, 1", "8, 8, 1"), ("[loop]", "[unroll]"), ("[loop]", ""), ("[branch]", "[flatten]"),
                         ("[branch]", "")):
            self.assertNotEqual(self.key_of(body.replace(old, new), "cs_6_6"), key, (old, new))
        mesh = ('struct Corner { float4 at : SV_Position; };\n[outputtopology("line")] [numthreads(1, 1, 1)]\n'
                "void Main(out vertices Corner v[2], out indices uint2 t[2])\n{\n    SetMeshOutputCounts(2, 1);\n"
                "    v[0].at = v[1].at = 0.0f;\n    t[0] = uint2(0, 1);\n}\n")
        lines = self.key_of(mesh, "ms_6_6")
        triangles = self.key_of(mesh.replace('"line"', '"triangle"').replace("uint2", "uint3")
                                .replace("(0, 1)", "(0, 1, 1)"), "ms_6_6")
        self.assertTrue(lines and triangles and lines != triangles)

    def test_the_front_end_reads_the_text_the_key_is_made_of(self):
        """A file that is saved in between, and put back before the inputs are looked at again, is seen by neither."""
        fill = ("RWStructuredBuffer<uint> image : register(u0);\n[numthreads(1, 1, 1)]\n"
                "void Main(uint3 id : SV_DispatchThreadID) { image[id.x] = 1u; }\n")
        key = self.key_of(fill, "cs_6_6")
        self.assertTrue(key)
        self.assertEqual(self.key_of(fill, "cs_6_6", lambda: self.source.write_text(fill.replace("1u", "2u"))), key)

    def test_a_macro_the_text_has_taken_back_does_not_come_again(self):
        fill = ("#undef abs\nRWStructuredBuffer<float> image : register(u0);\n[numthreads(1, 1, 1)]\n"
                "void Main(uint3 id : SV_DispatchThreadID) { image[id.x] = abs(image[id.y]); }\n")
        for macros in (["-D", "abs=floor"], ["-Dabs=floor"]):
            key = self.key_of(fill, "cs_6_6", macros=macros)
            self.assertTrue(key)
            self.assertNotEqual(self.key_of(fill.replace("= abs(", "= floor("), "cs_6_6", macros=macros), key)

    def test_an_edit_taken_back_during_the_compile_is_not_stored(self):
        """DXC had read the text in between, and its program went under the key of the one before and after."""
        text = self.source.read_text()
        invoke = CACHE.invoke

        def edited(shader, extra):
            if extra[0] != "-Fo":
                return invoke(shader, extra)
            self.source.write_text(text.replace("= VALUE;", "= VALUE + 5u;"))
            try:
                return invoke(shader, extra)
            finally:
                self.source.write_text(text)

        shader = dict(self.table["shaders"][0], id=self.ids[0], compiler=DXC)
        cache = self.root / "store"
        cache.mkdir()
        with patch.object(CACHE, "invoke", edited), self.assertRaisesRegex(RuntimeError, "changed during compilation"):
            CACHE.compile_one(shader, CACHE.Snapshot(), cache, False)
        self.assertEqual([path for path in cache.iterdir() if path.suffix in (".z", ".same")], [])
        self.assertTrue(CACHE.compile_one(shader, CACHE.Snapshot(), cache, False)[4])

    def test_a_forced_compile_leaves_the_object_it_had_borrowed(self):
        self.run_tool()
        objects = self.root / "shader-cache/v1"
        before = {path.name: path.read_bytes() for path in objects.glob("*.z")}
        self.header.write_text("// a word more\n" + self.header.read_text())
        self.assertEqual(self.run_tool()["compiled"], 0)
        self.assertEqual(self.run_tool("--force")["compiled"], 2)
        after = {path.name: path.read_bytes() for path in objects.glob("*.z")}
        self.assertEqual({name: after[name] for name in before}, before)
        self.assertGreater(len(after), len(before))  # under the key of its own text
        self.assertEqual(self.run_tool()["hits"], 2)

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

    def changed_batch(self):
        self.run_tool()
        old = [path.read_bytes() for path in self.out]
        self.source.write_text(self.source.read_text().replace("= VALUE;", "= 5u;"))
        cache = self.root / "shader-cache/v1"
        snapshot = CACHE.Snapshot()
        batch = [CACHE.compile_one(dict(shader, compiler=DXC, id=name), snapshot, cache, False)
                 for name, shader in zip(self.ids, self.table["shaders"])]
        return batch, cache, old

    @unittest.skipUnless(os.name == "nt", "Windows open handles deny replacement")
    def test_publish_retries_output_held_open_until_released(self):
        batch, cache, old = self.changed_batch()
        replace = os.replace
        refused = []
        with self.out[1].open("rb") as held:
            def release_after_refusal(source, target):
                try:
                    replace(source, target)
                except PermissionError:
                    self.assertEqual(target, self.out[1])
                    if not held.closed:  # a scanner may refuse it once more
                        self.assertEqual(held.read(), old[1])
                        refused.append(target)
                        held.close()
                    raise
            with patch.object(CACHE.os, "replace", side_effect=release_after_refusal):
                changed, _ = CACHE.publish(batch, self.manifest, self.manifest.read_bytes(), cache)
        self.assertEqual(refused, [self.out[1]])
        self.assertCountEqual(changed, self.ids)
        self.assertEqual([path.read_bytes() for path in self.out], [item[3] for item in batch])
        self.assertEqual(sorted(self.out[1].parent.iterdir()), self.out)

    @unittest.skipUnless(os.name == "nt", "Windows open handles deny replacement")
    def test_publish_times_out_with_filename_and_rolls_back_held_output(self):
        batch, cache, old = self.changed_batch()
        with self.out[1].open("rb"), self.assertRaises(PermissionError) as failure:
            CACHE.publish(batch, self.manifest, self.manifest.read_bytes(), cache)
        self.assertIn(str(self.out[1]), str(failure.exception))
        self.assertIn("replacement refused", str(failure.exception))
        self.assertEqual([path.read_bytes() for path in self.out], old)
        self.assertEqual(sorted(self.out[1].parent.iterdir()), self.out)


if __name__ == "__main__":
    unittest.main()
