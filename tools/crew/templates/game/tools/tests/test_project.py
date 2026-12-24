"""The project's entry: which of the engine's programs it starts, what it shows of them, and numbers to try."""

from __future__ import annotations

import contextlib
import io
import os
import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import project


class Engine(unittest.TestCase):
    def setUp(self) -> None:
        scratch = project.scratch_folder()
        self.folder = scratch.__enter__()
        self.addCleanup(scratch.__exit__, None, None, None)
        source = mock.patch.dict(os.environ, {"AIR_ENGINE_SOURCE": str(self.folder)})
        source.start()
        self.addCleanup(source.stop)
        project.engine.cache_clear()
        self.addCleanup(project.engine.cache_clear)

    def build(self, place: str) -> list[str]:
        file = self.folder / place / ("aircli.exe" if os.name == "nt" else "aircli")
        file.parent.mkdir(parents=True)
        file.write_text("", encoding="utf-8")
        return [str(file)]

    def test_what_was_built_is_found_in_either_kind_of_tree_and_a_release_first(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            project.program("aircli")
        self.assertIn("has no aircli", str(raised.exception))
        for place in ("build/apps/aircli", "build/apps/aircli/Debug", "build-release/apps/aircli",
                      "build/apps/aircli/Release", "bin/aircli"):  # each goes before those above it
            self.assertEqual(self.build(place), project.program("aircli"))

    def test_the_shaders_are_the_kits_or_the_checkouts(self) -> None:
        self.assertEqual(project.shaders(), [])
        for place in ("build/shaders", "shaders"):
            (self.folder / place).mkdir(parents=True)
            self.assertEqual(project.shaders(), ["--shaders", str(self.folder / place)])

    def test_a_picture_is_what_the_engine_rendered(self) -> None:
        pixels = bytes(range(2 * 3 * 3))
        project.write_png(self.folder / "a.png", b"P6\n2 3\n255\n" + pixels)
        png = (self.folder / "a.png").read_bytes()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        chunks, at = {}, 8
        while at < len(png):
            size, kind = struct.unpack(">I4s", png[at:at + 8])
            data = png[at + 8:at + 8 + size]
            self.assertEqual(png[at + 8 + size:at + 12 + size], struct.pack(">I", zlib.crc32(kind + data)))
            chunks[kind], at = data, at + 12 + size
        self.assertEqual(chunks[b"IHDR"], struct.pack(">IIBBBBB", 2, 3, 8, 2, 0, 0, 0))
        rows = zlib.decompress(chunks[b"IDAT"])
        self.assertEqual(rows, b"".join(b"\0" + pixels[row * 6:row * 6 + 6] for row in range(3)))


class Pictures(unittest.TestCase):
    def test_the_play_of_that_name_comes_before_those_that_hold_it(self) -> None:
        files = ["tests/plays/long_walk.json", "tests/plays/walk.json", "tests/plays/walk_back.json"]
        for name, meant in (("walk", files[1]), ("back", files[2]), ("long", files[0])):
            seen = []
            with mock.patch.object(project, "plays", lambda names: [f for f in files if names[0] in f]), \
                    mock.patch.object(project, "program", lambda _: ["aircli"]), \
                    mock.patch.object(project, "shaders", list), \
                    mock.patch.object(project.subprocess, "run",
                                      lambda command, **_: seen.extend(command) or
                                      subprocess.CompletedProcess(command, 1, "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(project.picture(name, 1.0))
            self.assertEqual(meant, seen[seen.index("--play") + 1])


class Steps(unittest.TestCase):
    def show(self, code: int, text: str, always: str = "") -> tuple[bool, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = project.step("scripts", subprocess.CompletedProcess([], code, text), always)
        return ok, out.getvalue()

    def test_what_failed_is_shown_whole_and_a_warning_always(self) -> None:
        said = "a.luau:1:1: warning: lost at a hot reload\nmuch else\nok (3 files)\n"
        self.assertEqual(self.show(0, said), (True, "scripts: ok - (3 files)\n"))
        self.assertEqual(self.show(0, said, "warning:"),
                         (True, "a.luau:1:1: warning: lost at a hot reload\nscripts: ok - (3 files)\n"))
        self.assertEqual(self.show(1, "a.luau:1:1: error: no\nFAIL (1 errors)\n"),
                         (False, "a.luau:1:1: error: no\nscripts: FAIL - (1 errors)\n"))
        self.assertEqual(self.show(1, "", "warning:"), (False, "scripts: FAIL - it said nothing\n"))


class Changes(unittest.TestCase):
    def test_a_number_is_changed_in_a_copy_and_a_misspelt_one_refused(self) -> None:
        rules = {"walker": {"speed": 2, "name": "a"}}
        self.assertEqual(project.changed(rules, ["walker.speed=3.5", "walker.name=b"]),
                         {"walker": {"speed": 3.5, "name": "b"}})
        self.assertEqual(rules["walker"]["speed"], 2)
        for change in ("walker.sped=1", "runner.speed=1", "walker.speed.x=1"):
            with self.assertRaises(SystemExit):
                project.changed(rules, [change])


if __name__ == "__main__":
    unittest.main()
