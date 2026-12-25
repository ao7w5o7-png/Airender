"""Changed-line clang-tidy checks, without requiring clang-tidy or a compiler installation."""

from __future__ import annotations

import json
import os
import re
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from crewtest import CrewCase

from crew import buildtools, gates, store  # noqa: E402


class Tidy(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = store.new_folder("crew-tidy-").resolve()
        self.addCleanup(shutil.rmtree, self.tree, True)
        self.build = self.tree / "build"
        self.build.mkdir()
        self.cpp = ["src/core/A.cpp", "apps/tool/B.cpp", "tests/C.cpp", "tests/D.cpp"]
        for name in self.cpp:
            path = self.tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"int Good();\n")
        self.office = mock.Mock()
        self.repo = SimpleNamespace(config={"gates": {"integration": {"config": "Release"}}})
        self.office.out_dir.return_value = self.tree / "out"
        self.office.tmp_dir.return_value = self.tree / "tmp"
        self.added = {name: [(7, "new line")] for name in self.cpp}

    def diagnostic(self, name: str, line: int, severity: str = "error", check: str = "bugprone-test") -> str:
        return f"{self.tree / name}:{line}:3: {severity}: bad: example [{check}]\n"

    def run_check(self, output: str = "", code: int = 0, files: list[str] | None = None) -> dict:
        with mock.patch.object(buildtools, "find_clang_tidy", return_value="tidy"), \
                mock.patch.object(buildtools, "tidy_arguments", return_value={name: ["--"] for name in self.cpp}), \
                mock.patch.object(buildtools, "run_logged", return_value=(code, 0.1, output)) as runner:
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool", files or self.cpp, self.added)[0]
        self.runner = runner
        return result

    def test_new_errors_fail_and_older_errors_are_counted_once(self) -> None:
        output = self.diagnostic(self.cpp[0], 7) + self.diagnostic(self.cpp[0], 2)
        result = self.run_check(output, 1)
        self.assertFalse(result["ok"])
        self.assertIn("1 errors on added lines", result["detail"][0])
        self.assertIn("src/core/A.cpp:7: bad: example [bugprone-test]", result["detail"])
        self.assertIn("older errors: 1 in src/core/A.cpp (not held; see log)", result["detail"])
        self.assertIn(output, Path(result["log"]).read_text(encoding="utf-8"))

    def test_only_older_errors_pass_and_are_visible(self) -> None:
        result = self.run_check(self.diagnostic(self.cpp[0], 2), 1)
        self.assertTrue(result["ok"])
        self.assertIn("older errors: 1", buildtools.report([result]))

    def test_changed_header_errors_count_but_untouched_headers_and_warnings_do_not(self) -> None:
        header = "src/core/include/air/core/Changed.h"
        files = self.cpp + [header]
        self.added[header] = [(7, "new line")]
        output = (self.diagnostic(header, 7, check="readability-identifier-naming,-warnings-as-errors")
                  + self.diagnostic("src/core/Untouched.h", 7)
                  + self.diagnostic(self.cpp[0], 7, "warning"))
        new, older = gates.tidy_errors(output, self.tree, files, self.added)
        self.assertEqual(len(new), 1)
        self.assertIn(header + ":7:", next(iter(new)))
        self.assertEqual(older, set())
        self.assertFalse(self.run_check(output, 1, files)["ok"])
        command = self.runner.call_args.args[0]
        pattern = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--header-filter="))
        self.assertRegex(str(self.tree / header), pattern)
        self.assertRegex(str(self.tree / header).replace("/", "\\"), pattern)
        self.assertIsNone(re.search(pattern, str(self.tree / "src/core/Untouched.h")))

    def test_windows_paths_are_normalized_and_outside_files_are_ignored(self) -> None:
        output = self.diagnostic(self.cpp[0], 7).replace("/", "\\")
        output += self.diagnostic("other/A.cpp", 7)
        new, _ = gates.tidy_errors(output, self.tree, self.cpp, self.added)
        self.assertEqual(len(new), 1)

    def test_cpp_compatible_shader_headers_are_checked(self) -> None:
        header = "src/renderer/include/air/renderer/shader/Changed.hlsli"
        self.added[header] = [(7, "new line")]
        result = self.run_check(self.diagnostic(header, 7), 1, self.cpp + [header])
        self.assertFalse(result["ok"])
        command = self.runner.call_args.args[0]
        pattern = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--header-filter="))
        self.assertRegex(str(self.tree / header), pattern)

    def test_missing_tool_passes_with_an_explicit_skip(self) -> None:
        with mock.patch.object(buildtools, "find_clang_tidy", return_value=None), \
                mock.patch.object(buildtools, "run_logged") as runner:
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool", self.cpp, self.added)[0]
        self.assertTrue(result["ok"])
        self.assertIn("not checked: clang-tidy not found", buildtools.report([result]))
        runner.assert_not_called()

    def test_missing_build_tree_passes_with_an_explicit_skip(self) -> None:
        self.build.rmdir()
        with mock.patch.object(buildtools, "find_clang_tidy", return_value="tidy"):
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool", self.cpp, self.added)[0]
        self.assertTrue(result["ok"])
        self.assertEqual(result["detail"], ["not checked: no build tree"])

    def test_timeout_passes_and_names_every_unchecked_file(self) -> None:
        result = self.run_check(self.diagnostic(self.cpp[0], 7), buildtools.TIMED_OUT)
        self.assertTrue(result["ok"], "unfinished output cannot establish a finding")
        for name in self.cpp:
            self.assertIn(f"not checked: {name} (time budget)", result["detail"])
        for call in self.runner.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 0)
            self.assertLessEqual(call.kwargs["timeout"], gates.TIDY_SECONDS)

    def test_queued_files_share_the_deadline(self) -> None:
        now = [0.0]

        def finish(*args, **kwargs):
            now[0] = gates.TIDY_SECONDS + 1
            return 0, 1.0, ""

        with mock.patch.object(buildtools, "find_clang_tidy", return_value="tidy"), \
                mock.patch.object(buildtools, "tidy_arguments", return_value={name: ["--"] for name in self.cpp}), \
                mock.patch.object(buildtools, "run_logged", side_effect=finish) as runner, \
                mock.patch.object(gates, "TIDY_WORKERS", 1), \
                mock.patch.object(gates.time, "monotonic", side_effect=lambda: now[0]):
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool", self.cpp, self.added)[0]
        self.assertTrue(result["ok"])
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(sum("time budget" in text for text in result["detail"]), 3)

    def test_small_files_go_first(self) -> None:
        (self.tree / self.cpp[0]).write_bytes(b"int Good();\n" * 9)
        with mock.patch.object(gates, "TIDY_WORKERS", 1):
            self.run_check()
        order = [call.args[0][1] for call in self.runner.call_args_list]
        self.assertEqual(order, [str(self.tree / name) for name in sorted(self.cpp[1:]) + self.cpp[:1]])

    def test_missing_compile_settings_are_named(self) -> None:
        with mock.patch.object(buildtools, "find_clang_tidy", return_value="tidy"):
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool", self.cpp, self.added)[0]
        self.assertTrue(result["ok"])
        self.assertIn("not checked: tests/C.cpp (no compile settings)", result["detail"])

    def test_tool_failure_is_named_as_not_checked(self) -> None:
        result = self.run_check("configuration error\n", 1)
        self.assertTrue(result["ok"])
        self.assertIn("not checked: tests/C.cpp (clang-tidy exit 1; see log)", result["detail"])
        result = self.run_check("cannot launch\n", 127)
        self.assertTrue(result["ok"])
        self.assertIn("not checked: tests/C.cpp (could not run; see log)", result["detail"])

    def test_compiler_errors_still_refuse_added_lines_and_name_incomplete_analysis(self) -> None:
        result = self.run_check(self.diagnostic(self.cpp[0], 7, check="clang-diagnostic-error"), 1)
        self.assertFalse(result["ok"])
        self.assertIn("not checked: tests/C.cpp (compiler errors interrupted analysis; see log)", result["detail"])

    def test_malformed_build_settings_are_an_explicit_skip(self) -> None:
        (self.build / "Broken.vcxproj").write_bytes(b"<broken")
        with mock.patch.object(buildtools, "find_clang_tidy", return_value="tidy"):
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool", self.cpp, self.added)[0]
        self.assertTrue(result["ok"])
        self.assertIn("not checked: cannot read build settings", result["detail"][0])

    def test_headers_deleted_sources_and_other_folders_launch_nothing(self) -> None:
        with mock.patch.object(buildtools, "find_clang_tidy") as finder:
            result = gates.check_tidy(self.office, self.repo, self.tree, "tool",
                                     ["src/Deleted.cpp", "src/A.h", "tools/Other.cpp"], {})
        self.assertEqual(result, [])
        finder.assert_not_called()

    def test_compile_database_only_returns_listed_sources(self) -> None:
        (self.build / "compile_commands.json").write_bytes(json.dumps([
            {"directory": str(self.tree), "file": self.cpp[0], "command": "c++ -c A.cpp"}
        ]).encode())
        result = buildtools.tidy_arguments(self.build, self.tree, self.cpp, "Release")
        self.assertEqual(result, {self.cpp[0]: ["-p", str(self.build / "clang-tidy" / "Release")]})

    def test_a_precompiled_header_is_left_out(self) -> None:
        """clang-tidy cannot read the compiler's own, and fails on a source that is told to use it."""
        for used in ("/Yu{0}.hxx /Fp{0}.cxx.pch /FI{0}.hxx", '"/Yu{0}.hxx" "/Fp{0}.cxx.pch" "/FI{0}.hxx"',
                     '/Yu"{0}.hxx" /Fp"{0}.cxx.pch" /FI"{0}.hxx"'):
            header = "F:/{0}/CMakeFiles/air_std.dir/Release/cmake_pch".format("My Builds" if '"' in used else "Builds")
            (self.build / "compile_commands.json").write_bytes(json.dumps([
                {"directory": str(self.tree), "file": self.cpp[0],
                 "command": f'cl.exe /W4 {used.format(header)} /I"F:/My Builds/include" /c A.cpp'}]).encode())
            folder = Path(buildtools.tidy_arguments(self.build, self.tree, self.cpp, "Release")[self.cpp[0]][1])
            entry, = json.loads((folder / "compile_commands.json").read_bytes())
            self.assertEqual(entry["command"], 'cl.exe /W4 /I"F:/My Builds/include" /c A.cpp')

    def test_a_tree_of_several_configurations_is_analysed_once(self) -> None:
        entries = [{"directory": str(self.build), "file": str(self.tree / name), "command": "cl.exe",
                    "output": f"CMakeFiles\\a.dir\\{config}\\{name}.obj".replace("\\", os.sep)}
                   for name in self.cpp[:2] for config in ("Debug", "Release", "RelWithDebInfo")]
        (self.build / "compile_commands.json").write_bytes(json.dumps(entries).encode())
        result = buildtools.tidy_arguments(self.build, self.tree, self.cpp, "Release")
        self.assertEqual(set(result), set(self.cpp[:2]))
        folder = Path(result[self.cpp[0]][1])
        self.assertEqual(json.loads((folder / "compile_commands.json").read_bytes()), entries[1::3])

    def test_visual_studio_settings_select_configuration_source_and_external_includes(self) -> None:
        project = self.build / "Test.vcxproj"
        project.write_bytes(b'''<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
<ItemGroup><ClCompile Include="../src/core/A.cpp" /></ItemGroup>
<ItemDefinitionGroup Condition="'$(Configuration)|$(Platform)'=='Debug|x64'">
<ClCompile><PreprocessorDefinitions>DEBUG</PreprocessorDefinitions></ClCompile></ItemDefinitionGroup>
<ItemDefinitionGroup Condition="'$(Configuration)|$(Platform)'=='Release|x64'">
<ClCompile><AdditionalIncludeDirectories>../src/core/include;%(AdditionalIncludeDirectories)</AdditionalIncludeDirectories>
<PreprocessorDefinitions>NDEBUG;NAME=&quot;text&quot;;%(PreprocessorDefinitions)</PreprocessorDefinitions>
<AdditionalOptions>%(AdditionalOptions) /external:I &quot;../deps/with spaces&quot; /external:I ../deps/plain /utf-8</AdditionalOptions>
</ClCompile></ItemDefinitionGroup></Project>''')
        result = buildtools.tidy_arguments(self.build, self.tree, self.cpp, "Release")
        self.assertEqual(set(result), {self.cpp[0]})
        args = result[self.cpp[0]]
        self.assertIn("--driver-mode=cl", args)
        self.assertIn("/std:c++20", args)
        self.assertIn("/DNDEBUG", args)
        self.assertIn('/DNAME="text"', args)
        self.assertNotIn("/DDEBUG", args)
        self.assertIn("/I" + str(self.tree / "src/core/include"), args)
        self.assertIn("/I" + str(self.tree / "deps/with spaces"), args)
        self.assertIn("/I" + str(self.tree / "deps/plain"), args)
        self.assertFalse(any("%(" in arg for arg in args))

    def test_finder_uses_path_or_the_builds_visual_studio_instance(self) -> None:
        with mock.patch.object(buildtools.shutil, "which", return_value="/tools/clang-tidy"):
            self.assertEqual(buildtools.find_clang_tidy(self.build), "/tools/clang-tidy")
        candidate = self.tree / "VS/VC/Tools/Llvm/x64/bin/clang-tidy.exe"
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(b"")
        (self.build / "CMakeCache.txt").write_bytes(
            f"CMAKE_GENERATOR_INSTANCE:INTERNAL={self.tree / 'VS'}\n".encode())
        with mock.patch.object(buildtools.shutil, "which", return_value=None), \
                mock.patch.dict(buildtools.os.environ, {}, clear=True):
            self.assertEqual(buildtools.find_clang_tidy(self.build), str(candidate))
            candidate.unlink()
            self.assertIsNone(buildtools.find_clang_tidy(self.build))


class TidyGate(CrewCase):
    FILES = {"tests/Tidy.cpp": "int Old();\n"}

    def test_static_gate_refuses_added_errors_and_passes_older_errors(self) -> None:
        self.new_task(role="tools", title="Check added C++ lines", paths=("tests/**",), force=True)
        self.ok("next", "--agent", "tool")
        tree = self.worktree("tool")
        (tree / "build").mkdir(exist_ok=True)
        self.write("tests/Tidy.cpp", "int Old();\nint Added();\n", tree)
        with mock.patch.object(buildtools, "find_clang_tidy", return_value="tidy"), \
                mock.patch.object(buildtools, "tidy_arguments", return_value={"tests/Tidy.cpp": ["--"]}), \
                mock.patch.object(gates, "check_format", return_value=[]), \
                mock.patch.object(buildtools, "run_logged") as runner:
            runner.return_value = (1, 0.1, f"{tree / 'tests/Tidy.cpp'}:1:1: error: old [bugprone-test]\n")
            passed = self.ok("gate", "--agent", "tool", "--static")
            self.assertIn("older errors: 1", passed)
            runner.return_value = (1, 0.1, f"{tree / 'tests/Tidy.cpp'}:2:1: error: added [bugprone-test]\n")
            refused = self.refused("gate", "--agent", "tool", "--static")
            self.assertIn("tests/Tidy.cpp:2: added [bugprone-test]", refused)


if __name__ == "__main__":
    unittest.main()
