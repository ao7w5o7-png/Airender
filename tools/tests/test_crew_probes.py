"""Probes: a change measured against the integration branch, and a review that answers every dimension."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import unittest
import zlib
from unittest import mock

from crewtest import ENGINE_RULES, CrewCase, git

from crew import board, gates, launch, loop, pictures, probes, store  # noqa: E402

# A stand-in for a renderer: it writes the report and the frame that `docs/design/frame.json` describes.
RENDER = r'''
import json
import os
import sys
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
# What the machine does to every run at this moment, whatever tree it runs: something else holds the GPU.
weather = json.loads(os.environ.get("CREW_TEST_WEATHER") or "{}")
spec["ms"] = spec["ms"] * weather.get("slow", 1.0)
spec["validation"] = spec.get("validation", []) + weather.get("validation", [])
frames = [{"gpu": {"frameMs": spec["ms"] * (3 if index == 0 else 1),
                   "scopes": [{"name": "Trace", "ms": spec["ms"] * 0.8}, {"name": "Tonemap", "ms": 0.1}]},
           "videoMemory": {"usageBytes": spec["vram"]}, "validationErrors": spec.get("validation", []),
           "cpuMs": spec["ms"] + 1.5 + index, "cpuWaitMs": spec["ms"] + index}
          for index in range(4)]
report = {"passed": not spec.get("errors"), "errors": spec.get("errors", []), "frames": frames}
if not spec.get("silent"):
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
shade = spec.get("shade", 100)
(out / "frame.ppm").write_bytes(b"P6\n4 2\n255\n" + bytes([shade, shade // 2, 0]) * 8)
if spec.get("dump"):
    crashes = Path(sys.argv[3])
    crashes.mkdir(parents=True, exist_ok=True)
    (crashes / "render-1.dmp").write_bytes(b"dump")
code = spec.get("exit", 0)
os._exit(code - (1 << 32) if code >= 1 << 31 else code)  # as the system reports a crash: an unsigned status
'''

COMPARE = r'''
import json
import sys
from pathlib import Path

first, second = (Path(name).read_bytes().split(b"\n", 3)[3] for name in sys.argv[1:3])
squares = sum((a - b) ** 2 for a, b in zip(first, second)) / max(1, len(first))
print(json.dumps({"rmse": (squares ** 0.5) / 255.0, "differingPixels": sum(a != b for a, b in zip(first, second))}))
'''

BASE = {"ms": 10.0, "vram": 256 * 1024 * 1024, "shade": 100}
PROBE = {
    "name": "frame", "about": "the test frame", "when": ["docs/design/**"],
    "run": ["{py}", "{root}/tools/render.py", "{root}/docs/design/frame.json", "{probe}", "{root}/out/crashes"],
    "report": "{probe}/report.json", "crashes": "out/crashes",
    "sound": [{"path": "passed", "is": True}, {"path": "errors", "empty": True},
              {"path": "frames.*.validationErrors", "empty": True}],
    "measure": [
        {"name": "frame time", "dimension": "performance", "path": "frames.*.gpu.frameMs", "last": 2,
         "reduce": "median", "unit": "ms", "worse": "higher", "warn": 0.05, "fail": 0.5},
        {"name": "trace", "dimension": "performance", "path": "frames.*.gpu.scopes[name=Trace].ms",
         "reduce": "median", "unit": "ms", "warn": 0.1},
        {"name": "cpu work", "dimension": "performance", "path": "frames.*.cpuMs", "minus": "frames.*.cpuWaitMs",
         "reduce": "median", "unit": "ms", "warn": 0.5},
        {"name": "video memory", "dimension": "memory", "path": "frames.*.videoMemory.usageBytes", "reduce": "max",
         "unit": "MiB", "scale": 1.0 / (1024 * 1024), "worse": "higher", "warn": 0.02, "max": 1024},
    ],
    "images": [{"name": "frame", "file": "{probe}/frame.ppm",
                "compare": ["{py}", "{root}/tools/compare.py", "{baseline}", "{file}"], "value": "rmse",
                "warn": 0.001}],
}
# A slow check, kept for the changes that can do most harm.
SLOW = {"name": "slow", "risk": "high", "when": PROBE["when"], "run": PROBE["run"], "report": PROBE["report"],
        "sound": PROBE["sound"]}
RULES = {**ENGINE_RULES, "gates": {**ENGINE_RULES["gates"], "probes": [PROBE, SLOW]}}


def ppm(width: int, height: int, colour: tuple[int, int, int]) -> bytes:
    return f"P6\n{width} {height}\n255\n".encode() + bytes(colour) * (width * height)


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    return struct.unpack(">II", data[16:24])


def png_pixels(data: bytes) -> bytes:
    """The rows of a PNG this crew wrote (one IDAT, no filter), without their filter bytes."""
    width, height = png_size(data)
    start = data.index(b"IDAT") + 4
    length = struct.unpack(">I", data[start - 8:start - 4])[0]
    raw = zlib.decompress(data[start:start + length])
    row = width * 3 + 1
    return b"".join(raw[offset + 1:offset + row] for offset in range(0, height * row, row))


class Reading(unittest.TestCase):
    """What a probe reads out of a report, without an office."""

    REPORT = {"passed": True, "errors": [], "frames": [
        {"gpu": {"frameMs": 30.0, "scopes": [{"name": "Trace", "ms": 8.0}, {"name": "Tonemap", "ms": 0.1}]},
         "memory": {"pools": {"a": {"usedBytes": 10}, "b": {"usedBytes": 30}}}, "validationErrors": []},
        {"gpu": {"frameMs": 10.0, "scopes": [{"name": "Trace", "ms": 9.0}]},
         "memory": {"pools": {"a": {"usedBytes": 12}}}, "validationErrors": []},
        {"gpu": {"frameMs": 11.0, "scopes": [{"name": "Trace", "ms": 7.0}]}, "validationErrors": []}]}

    def test_paths_name_keys_every_element_and_elements_by_a_field(self) -> None:
        self.assertEqual(probes.select(self.REPORT, "passed"), [True])
        self.assertEqual(probes.select(self.REPORT, "frames.*.gpu.frameMs"), [30.0, 10.0, 11.0])
        self.assertEqual(probes.select(self.REPORT, "frames.*.gpu.scopes[name=Trace].ms"), [8.0, 9.0, 7.0])
        self.assertEqual(probes.select(self.REPORT, "frames.*.gpu.scopes[name=Tonemap].ms"), [0.1])
        dotted = {"scopes": [{"name": "PathTracer.Trace", "ms": 8.2}, {"name": "PathTracer.Visibility", "ms": 1.0}]}
        self.assertEqual(probes.select(dotted, "scopes[name=PathTracer.Trace].ms"), [8.2])
        self.assertEqual(probes.select(self.REPORT, "frames.*.memory.pools.*.usedBytes"), [10, 30, 12])
        self.assertEqual(probes.select(self.REPORT, "frames.*.absent.value"), [])
        self.assertEqual(probes.select(self.REPORT, "absent"), [])
        for broken in ("frames.[broken", "frames..gpu", "frames[0]", ".frames", ""):
            with self.assertRaises(store.CrewError):
                probes.select(self.REPORT, broken)

    def test_values_are_reduced_over_the_frames_that_count(self) -> None:
        times = probes.numbers(probes.select(self.REPORT, "frames.*.gpu.frameMs"))
        self.assertEqual(probes.reduce(times[-2:], "median"), 10.5)
        self.assertEqual(probes.reduce([5.0, 9.0, 6.0, 12.0], "growth"), 7.0)  # from the first to the last
        self.assertEqual(probes.reduce(times, "max"), 30.0)
        self.assertEqual(probes.reduce(times, "min"), 10.0)
        self.assertEqual(probes.reduce(times, "last"), 11.0)
        self.assertEqual(probes.reduce(times, "count"), 3.0)
        self.assertIsNone(probes.reduce([], "median"))
        self.assertEqual(probes.numbers([1, 2.5, True, "3", None]), [1.0, 2.5])
        with self.assertRaises(store.CrewError):
            probes.reduce(times, "mode")

    def test_what_the_branch_lacks_or_exceeds_itself_is_not_held_against_a_change(self) -> None:
        entry = {**probes.MEASURE, "name": "growth", "path": "x", "warn": 0.1, "max": 64.0}
        self.assertEqual(probes.judge(entry, 80.0, 10.0, True)[0], "fail")   # past the limit, the branch within
        self.assertEqual(probes.judge(entry, 80.0, None, False)[0], "fail")  # nothing says the branch is past it
        self.assertEqual(probes.judge(entry, 80.0, 79.0, True)[0], "same")   # the branch is past it itself
        self.assertEqual(probes.judge(entry, 96.0, 79.0, True)[0], "worse")  # and this change adds to it
        # A value neither side reports (a pass that was renamed) is the probe's to mend, not a change's.
        self.assertEqual(probes.judge(entry, None, None, True)[0], "absent")
        self.assertEqual(probes.judge(entry, None, 5.0, True)[0], "missing")
        self.assertEqual(probes.judge(entry, None, None, False)[0], "missing")
        self.assertNotIn("absent", probes.FLAGGED)

    def test_a_time_fails_a_gate_only_against_a_baseline_measured_in_it(self) -> None:
        probe = {"name": "frame", "about": ""}
        result = {"problems": [], "sound": True, "values": {}, "files": {}, "folder": "x", "log": "x.log", "at": ""}
        rows = [{"kind": "value", "name": "frame time", "dimension": "performance", "unit": "ms", "value": 16.0,
                 "base": 10.0, "delta": 0.6, "verdict": "fail", "note": "", "sheet": ""},
                {"kind": "value", "name": "trace", "dimension": "performance", "unit": "ms", "value": 9.0,
                 "base": 8.0, "delta": 0.125, "verdict": "worse", "note": "", "sheet": ""}]
        kept = {"commit": "c" * 40, "at": "2026-01-01T10:00:00+00:00"}
        fresh = probes.as_step(probe, result, rows, kept, "", {"performance"}, 1.0)
        self.assertFalse(fresh["ok"])
        stale = probes.as_step(probe, result, rows, kept, "", {"performance"}, 1.0, fresh=False)
        self.assertTrue(stale["ok"])  # what else the machine ran when the baseline was kept is not known
        self.assertTrue(stale["always"])
        self.assertEqual(stale["probe"]["flags"], ["performance"])  # still the reviewer's to answer
        self.assertIn("was not measured in this gate", stale["probe"]["note"])
        memory = [{**rows[0], "name": "video memory", "dimension": "memory", "unit": "MiB"}]
        self.assertFalse(probes.as_step(probe, result, memory, kept, "", set(), 1.0, fresh=False)["ok"])

    def test_what_the_branch_itself_lacks_or_exceeds_is_listed_for_the_director(self) -> None:
        probe = {"measure": [{**probes.MEASURE, "name": "video memory", "path": "a", "unit": "MiB", "max": 1024.0},
                             {**probes.MEASURE, "name": "trace", "path": "frames.*.gpu.scopes[name=Trace].ms"},
                             {**probes.MEASURE, "name": "frame time", "path": "b", "unit": "ms", "min": 1.0}]}
        amiss = probes.beyond(probe, {"values": {"video memory": 2000.0, "trace": None, "frame time": 10.0}})
        self.assertEqual(len(amiss), 2, amiss)
        self.assertIn("`video memory` is 2000 MiB, outside its limit (max 1024)", amiss[0])
        self.assertIn("`trace` is not in the report (frames.*.gpu.scopes[name=Trace].ms)", amiss[1])
        self.assertEqual(probes.beyond(probe, {"values": {"video memory": 9.0, "trace": 1.0, "frame time": 2.0}}), [])

    def test_the_harness_measures_whoever_started_it(self) -> None:
        with mock.patch.dict("os.environ", {"AIR_CREW_SESSION": "eng"}):
            self.assertFalse(probes.may_measure("eng"))  # inside its own session: the sandbox keeps it out
            self.assertTrue(probes.may_measure("tool"))  # a harness started from a session gates another's work
            self.assertTrue(probes.may_measure(""))
        with mock.patch.dict("os.environ"):
            os.environ.pop("AIR_CREW_SESSION", None)
            self.assertTrue(probes.may_measure("eng"))

    def test_a_folder_is_emptied_although_a_program_stands_in_it(self) -> None:
        folder = store.new_folder("crewtest-clear-")
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        (folder / "sub").mkdir()
        (folder / "sub" / "old.json").write_text("{}", encoding="utf-8")
        standing = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], cwd=folder,
                                    stdin=subprocess.PIPE)  # Windows does not remove a folder a program stands in
        try:
            self.assertEqual(store.clear_folder(folder), folder)
            self.assertEqual(list(folder.iterdir()), [])
        finally:
            standing.communicate(b"")
        with open(folder / "held.log", "wb") as stream:  # nor a file one has open
            stream.write(b"x")
            if os.name == "nt":
                with self.assertRaises(store.Unavailable) as refused:
                    store.clear_folder(folder)
                self.assertIn("held.log cannot be removed", str(refused.exception))
        store.clear_folder(folder)
        self.assertEqual(list(folder.iterdir()), [])

    def test_several_runs_give_the_best_value(self) -> None:
        self.assertEqual(probes.across([10.4, 10.1, 10.9], "higher"), 10.1)
        self.assertEqual(probes.across([58.0, 61.0], "lower"), 61.0)
        self.assertEqual(probes.across([1.0, 2.0, 9.0], "different"), 2.0)
        self.assertIsNone(probes.across([], "higher"))

    def test_a_value_is_judged_against_the_baselines(self) -> None:
        entry = {**probes.MEASURE, "warn": 0.05, "fail": 0.5}
        self.assertEqual(probes.judge(entry, 10.2, 10.0)[0], "same")
        self.assertEqual(probes.judge(entry, 11.0, 10.0)[0], "worse")
        self.assertEqual(probes.judge(entry, 16.0, 10.0)[0], "fail")
        self.assertEqual(probes.judge(entry, 8.0, 10.0)[0], "better")
        self.assertEqual(probes.judge(entry, 8.0, None)[0], "new")
        self.assertEqual(probes.judge(entry, None, 10.0)[0], "missing")
        self.assertAlmostEqual(probes.judge(entry, 11.0, 10.0)[1], 0.1)

    def test_what_is_worse_depends_on_the_value(self) -> None:
        rate = {**probes.MEASURE, "worse": "lower", "warn": 0.05}
        self.assertEqual(probes.judge(rate, 50.0, 60.0)[0], "worse")
        self.assertEqual(probes.judge(rate, 70.0, 60.0)[0], "better")
        count = {**probes.MEASURE, "worse": "different", "warn": 0.0}
        self.assertEqual(probes.judge(count, 61.0, 60.0)[0], "worse")
        self.assertEqual(probes.judge(count, 59.0, 60.0)[0], "worse")
        self.assertEqual(probes.judge(count, 60.0, 60.0)[0], "same")

    def test_noise_and_absolute_limits(self) -> None:
        small = {**probes.MEASURE, "warn": 0.05, "noise": 0.3}
        self.assertEqual(probes.judge(small, 1.25, 1.0)[0], "same")  # a quarter of a millisecond is noise
        self.assertEqual(probes.judge(small, 1.5, 1.0)[0], "worse")
        capped = {**probes.MEASURE, "max": 16.6}
        self.assertEqual(probes.judge(capped, 17.0, 16.0)[0], "fail")  # over the limit, and it was not before
        self.assertEqual(probes.judge(capped, 17.0, None)[0], "fail")
        self.assertEqual(probes.judge({**probes.MEASURE, "min": 1.0}, 0.5, None)[0], "fail")
        self.assertEqual(probes.judge(probes.MEASURE, 3.0, 0.0)[0], "worse")  # from nothing to something

    def test_a_run_is_sound_only_if_its_report_says_so(self) -> None:
        probe = {"sound": PROBE["sound"] + [{"path": "frames.*.gpu.frameMs", "max": 100}]}
        self.assertEqual(probes.unsound(probe, self.REPORT), [])
        lost = {**self.REPORT, "passed": False, "errors": ["device lost"]}
        problems = probes.unsound(probe, lost)
        self.assertIn("`passed` is false, not true", problems[0])
        self.assertIn("device lost", problems[1])
        noisy = json.loads(json.dumps(self.REPORT))
        noisy["frames"][1]["validationErrors"] = ["a texture is read in the wrong state"]
        self.assertIn("wrong state", probes.unsound(probe, noisy)[0])
        self.assertIn("absent", probes.unsound(probe, {"errors": []})[0])
        slow = json.loads(json.dumps(self.REPORT))
        slow["frames"][0]["gpu"]["frameMs"] = 250.0
        self.assertIn("reaches 250, over 100", probes.unsound(probe, slow)[0])

    def test_an_exit_code_is_named(self) -> None:
        self.assertIn("access violation", probes.exit_text(0xC0000005))
        self.assertIn("access violation", probes.exit_text(-1073741819))
        self.assertIn("timeout", probes.exit_text(124))
        self.assertEqual(probes.exit_text(2), "exit code 2")

    def test_a_tool_may_print_other_lines_around_its_json(self) -> None:
        self.assertEqual(probes.json_in('$ aircli compare a b\nreading\n{"rmse": 0.5,\n "psnr": 6}\n')["rmse"], 0.5)
        self.assertEqual(probes.json_in("no json here"), {})


class Pictures(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = store.new_folder("crewpictures-")
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)

    def test_a_ppm_becomes_a_png(self) -> None:
        source = self.folder / "a.ppm"
        source.write_bytes(ppm(3, 2, (10, 20, 30)))
        data = pictures.single(source, self.folder / "a.png").read_bytes()
        self.assertEqual(png_size(data), (3, 2))
        self.assertEqual(png_pixels(data), bytes((10, 20, 30)) * 6)

    def test_a_pfm_is_read_from_its_bottom_row_up(self) -> None:
        # Two rows of one pixel: the file's first row is the picture's bottom one.
        source = self.folder / "a.pfm"
        source.write_bytes(b"PF\n1 2\n-1.0\n" + struct.pack("<3f", 0.0, 0.0, 0.0) + struct.pack("<3f", 1.0, 0.5, 2.0))
        width, height, pixels = pictures.read_image(source)
        self.assertEqual((width, height), (1, 2))
        self.assertEqual(pixels, bytes((255, 128, 255)) + bytes((0, 0, 0)))
        linear = pictures.read_image(source, "linear")[2]
        self.assertEqual(linear[:3], bytes((255, 186, 255)))  # 0.5 linear is about 186 once encoded

    def test_a_sheet_stacks_both_frames_and_their_difference(self) -> None:
        first, second = self.folder / "a.ppm", self.folder / "b.ppm"
        first.write_bytes(ppm(2, 2, (100, 100, 100)))
        second.write_bytes(ppm(2, 2, (104, 100, 90)))
        data = pictures.sheet(first, second, self.folder / "sheet.png", gain=8).read_bytes()
        self.assertEqual(png_size(data), (2, 6))
        rows = png_pixels(data)
        self.assertEqual(rows[:3], bytes((100, 100, 100)))
        self.assertEqual(rows[12:15], bytes((104, 100, 90)))
        self.assertEqual(rows[24:27], bytes((32, 0, 80)))

    def test_frames_of_two_sizes_are_shown_without_a_difference(self) -> None:
        first, second = self.folder / "a.ppm", self.folder / "b.ppm"
        first.write_bytes(ppm(2, 1, (1, 2, 3)))
        second.write_bytes(ppm(4, 2, (4, 5, 6)))
        self.assertEqual(png_size(pictures.sheet(first, second, self.folder / "s.png").read_bytes()), (4, 3))

    def test_what_is_no_image_is_refused(self) -> None:
        source = self.folder / "a.txt"
        source.write_bytes(b"hello")
        with self.assertRaises(store.CrewError):
            pictures.read_image(source)


class Measured(CrewCase):
    """A repository with one probe: a change of `docs/design/frame.json` is measured."""

    RULES = json.dumps(RULES, indent=2) + "\n"
    FILES = {"tools/render.py": RENDER, "tools/compare.py": COMPARE, ".gitignore": "build*/\n__pycache__/\nout/\n",
             "docs/design/frame.json": json.dumps(BASE) + "\n"}

    def change(self, agent: str = "des", strict: tuple[str, ...] = (), **values) -> str:
        """A task that changes what the renderer is told, in its author's worktree."""
        options = {"strict": list(strict)} if strict else {}
        task = self.new_task(**options)
        self.ok("next", "--agent", agent)
        self.write("docs/design/frame.json", json.dumps({**BASE, **values}) + "\n", self.worktree(agent))
        return task

    def hand(self, task: str, agent: str = "des") -> tuple[int, str]:
        return self.crew("deliver", "--agent", agent, "--report", self.report(agent, task))

    def rows(self, task: str) -> dict[str, dict]:
        record = gates.last_record(self.office, task)
        return {row["name"]: row for data in probes.evidence(record["steps"]) for row in data["rows"]}

    def baselines(self) -> int:
        return sum(event["kind"] == "probe.baseline" for event in self.office.events())

    def weather(self, **what):
        """The machine in another state for every run started meanwhile, the integration branch's too."""
        return mock.patch.dict("os.environ", {"CREW_TEST_WEATHER": json.dumps(what)})

    def test_a_change_within_the_noise_is_the_same(self) -> None:
        task = self.change(ms=10.2)
        code, text = self.hand(task)
        self.assertEqual(code, 0, text)
        rows = self.rows(task)
        self.assertEqual({name: row["verdict"] for name, row in rows.items()},
                         {"frame time": "same", "trace": "same", "cpu work": "same", "video memory": "same",
                          "frame": "same"})
        self.assertAlmostEqual(rows["cpu work"]["value"], 1.5)  # each frame's time less what it waited
        self.assertAlmostEqual(rows["frame time"]["value"], 10.2)
        self.assertAlmostEqual(rows["frame time"]["base"], 10.0)  # the first frame's 30 ms is left out
        self.assertAlmostEqual(rows["video memory"]["value"], 256.0)
        self.assertEqual(board.probe_flags(self.task(task)), [])
        self.assertEqual(gates.last_record(self.office, task)["probes"], "run")
        kept = probes.stored(self.office, self.office.repo("engine"), probes.definitions(self.office.repo("engine"))[0])
        self.assertEqual(kept[0]["commit"], self.office.repo("engine").head())
        self.assertEqual(self.baselines(), 1)

    def test_a_slower_frame_is_flagged_and_the_review_has_to_answer_it(self) -> None:
        task = self.change(ms=12.0)
        code, text = self.hand(task)
        self.assertEqual(code, 0, text)
        self.assertIn("frame time: 12 ms, baseline 10 ms (+20.0%): worse", text)
        self.assertEqual(self.rows(task)["frame time"]["verdict"], "worse")
        self.assertEqual(board.probe_flags(self.task(task)), ["performance"])
        brief = self.ok("next", "--agent", "rev")
        self.assertIn("FLAGGED: performance", brief)
        self.assertIn("| frame time | performance | 12 ms | 10 ms | +20.0% | WORSE |", brief)
        path = self.write("r.md", "Read the diff.\n" + self.dimensions(performance="n/a - a document"),
                          self.root / "out" / "rev")
        refused = self.refused("review", "--agent", "rev", task, "--verdict", "approve", "--file", path)
        self.assertIn("Performance: the delivery's probes flagged it", refused)
        self.assertIn("approved", self.review("rev", task, performance="ok - the note asks for the slower setting"))

    def test_a_frame_far_slower_fails_the_gate(self) -> None:
        task = self.change(ms=16.0)
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("FAIL probe frame", text)
        self.assertIn("frame time: 16 ms, baseline 10 ms (+60.0%): fail", text)
        self.assertEqual(self.task(task)["status"], "doing")
        brief = self.ok("brief", "--agent", "des")  # the author is told what to mend, with the numbers
        self.assertIn("The last gate", brief)
        self.assertIn("| frame time | performance | 16 ms | 10 ms | +60.0% | FAIL |", brief)

    def test_a_faster_frame_is_better_and_nothing_to_answer(self) -> None:
        task = self.change(ms=7.0)
        self.assertEqual(self.hand(task)[0], 0)
        self.assertEqual(self.rows(task)["frame time"]["verdict"], "better")
        self.assertEqual(board.probe_flags(self.task(task)), [])

    def test_more_memory_is_flagged_and_too_much_fails(self) -> None:
        task = self.change(vram=300 * 1024 * 1024)
        self.assertEqual(self.hand(task)[0], 0)
        self.assertEqual(board.probe_flags(self.task(task)), ["memory"])
        self.review("rev", task, verdict="changes")
        self.ok("next", "--agent", "des")
        self.write("docs/design/frame.json", json.dumps({**BASE, "vram": 2048 * 1024 * 1024}) + "\n",
                   self.worktree("des"))
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("video memory: 2048 MiB", text)

    def test_a_run_with_errors_is_not_sound(self) -> None:
        task = self.change(errors=["D3D12: device removed"])
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("`passed` is false, not true", text)
        self.assertIn("device removed", text)
        data = probes.evidence(gates.last_record(self.office, task)["steps"])[0]
        self.assertFalse(data["sound"])
        self.assertEqual(data["flags"], ["stability"])
        self.assertEqual(data["rows"], [])  # the values of a run that is not sound do not count

    def test_validation_messages_fail_it(self) -> None:
        task = self.change(validation=["a texture is read in the wrong state"])
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("wrong state", text)

    def test_a_crash_is_named(self) -> None:
        task = self.change(exit=0xC0000005, silent=True)
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("access violation", text)

    def test_a_dump_left_behind_fails_it_although_the_run_ended_well(self) -> None:
        task = self.change(dump=True)
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("render-1.dmp", text)
        self.assertIn("a crash on the CPU or a lost GPU device", text)

    def test_a_run_without_its_report_fails(self) -> None:
        task = self.change(silent=True)
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("it wrote no report", text)

    def test_a_picture_that_moved_is_flagged_with_a_sheet_to_look_at(self) -> None:
        task = self.change(shade=140)
        code, text = self.hand(task)
        self.assertEqual(code, 0, text)
        row = self.rows(task)["frame"]
        self.assertEqual(row["verdict"], "differs")
        self.assertGreater(row["value"], 0.05)
        self.assertEqual(board.probe_flags(self.task(task)), ["picture"])
        with open(row["sheet"], "rb") as stream:
            self.assertEqual(png_size(stream.read()), (4, 6))  # the baseline's frame, this one, the difference
        # It lies with the task, in the office: where a reviewer's sandbox reads and no later run overwrites.
        self.assertEqual(row["sheet"], str(self.office.task_dir(task) / "gate" / "001-frame-frame-sheet.png"))
        self.assertIn("gate/001-frame-frame-sheet.png", self.ok("next", "--agent", "rev"))

    def test_a_task_that_keeps_the_picture_fails_when_it_moves(self) -> None:
        task = self.change(strict=("picture",), shade=140)
        self.assertEqual(self.task(task)["strict"], ["picture"])
        code, text = self.hand(task)
        self.assertNotEqual(code, 0, text)
        self.assertIn("this task keeps the picture as it is", text)
        self.refused("task", "new", "--role", "design", "--title", "x", "--paths", "docs/design/**", "--accept", "y",
                     "--strict", "speed")

    def test_the_baseline_follows_the_merges(self) -> None:
        first = self.change(ms=10.2)
        self.assertEqual(self.hand(first)[0], 0)
        self.assertEqual(self.baselines(), 1)
        self.ok("next", "--agent", "rev")
        self.review("rev", first)
        merged = self.ok("merge", first)
        self.assertIn("baseline of probe frame measured at", merged)  # what the merged tree is compared with: now
        self.assertIn("ok   probe frame", merged)
        self.assertIn("the baseline of frame is now", merged)
        self.assertEqual(self.baselines(), 2)
        repo = self.office.repo("engine")
        kept = probes.stored(self.office, repo, probes.definitions(repo)[0])
        self.assertEqual(kept[0]["commit"], repo.head())
        self.assertAlmostEqual(kept[0]["values"]["frame time"], 10.2)
        second = self.change("des2", ms=10.3)
        self.assertEqual(self.hand(second, "des2")[0], 0)
        self.assertAlmostEqual(self.rows(second)["frame time"]["base"], 10.2)  # the merged tree's
        self.assertEqual(self.baselines(), 3)

    def test_a_session_takes_the_kept_baseline_and_a_gate_measures_the_branch(self) -> None:
        task = self.change(ms=10.2)
        self.assertEqual(self.hand(task)[0], 0)
        self.review("rev", task, verdict="changes")
        self.ok("next", "--agent", "des")
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 12.0}) + "\n", self.worktree("des"))
        with mock.patch.dict("os.environ", {"AIR_CREW_SESSION": "des", "AIR_CREW_AGENT": "des"}):
            text = self.ok("probe", "--agent", "des")  # a sandbox cannot build in the integration worktree
        self.assertIn("| frame time | performance | 12 ms | 10 ms | +20.0% | WORSE |", text)
        self.assertEqual(self.baselines(), 1)
        self.assertEqual(self.hand(task)[0], 0)
        self.assertEqual(self.baselines(), 2)
        # While a merge holds the integration worktree, the kept baseline serves, and the table says so.
        repo = self.office.repo("engine")
        probe = probes.definitions(repo)[0]
        held = store.CrewError("no baseline: a merge has held the worktree for 1 minutes")
        with mock.patch.object(probes, "measure_baseline", side_effect=held) as measuring:
            entry, note, measured = probes.baseline_for(self.office, repo, probe, repo.head())
        self.assertEqual((entry["commit"], measured), (repo.head(), False))
        self.assertIn("was not measured for this gate (no baseline: a merge has held", note)
        self.assertEqual(measuring.call_args.args[3], 60.0)  # a minute's wait; a doubted verdict waits it out
        with mock.patch.object(probes, "measure_baseline", side_effect=held) as measuring:
            probes.baseline_for(self.office, repo, probe, repo.head(), again=True)
        self.assertEqual(measuring.call_args.args[3], 2400.0)

    def test_a_change_is_compared_with_the_branch_as_the_machine_runs_it_now(self) -> None:
        first = self.change(ms=10.2)
        self.assertEqual(self.hand(first)[0], 0)
        self.review("rev", first, verdict="changes")
        self.ok("next", "--agent", "des")
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 10.3}) + "\n", self.worktree("des"))
        with self.weather(slow=1.3):  # the machine is busy: every frame takes longer, the branch's as well
            code, text = self.hand(first)
        self.assertEqual(code, 0, text)
        row = self.rows(first)["frame time"]
        self.assertAlmostEqual(row["value"], 13.39)
        self.assertAlmostEqual(row["base"], 13.0)  # measured again in the same weather: the change is not slower
        self.assertEqual(row["verdict"], "same")
        self.assertEqual(board.probe_flags(self.task(first)), [])
        self.assertEqual(self.baselines(), 2)
        self.review("rev", first, verdict="changes")
        self.ok("next", "--agent", "des")
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 12.0}) + "\n", self.worktree("des"))
        self.assertEqual(self.hand(first)[0], 0)  # a change that is slower stays flagged after the second look
        self.assertEqual(self.rows(first)["frame time"]["verdict"], "worse")
        self.assertAlmostEqual(self.rows(first)["frame time"]["base"], 10.0)
        self.assertEqual(self.baselines(), 3)

    def test_a_branch_that_does_not_pass_a_probe_itself_is_not_held_against_a_change(self) -> None:
        task = self.change(ms=10.2)
        with self.weather(validation=["the device was removed: another process holds its memory"]):
            code, text = self.hand(task)
        self.assertEqual(code, 0, text)
        self.assertIn("does not pass probe `frame` itself", text)
        self.assertIn("not held against this change", text)
        data = probes.evidence(gates.last_record(self.office, task)["steps"])[0]
        self.assertFalse(data["sound"])
        self.assertEqual(board.probe_flags(self.task(task)), ["stability"])  # told, and the reviewer answers it
        self.assertIn("does not pass probe `frame` itself", self.ok("inbox", "--agent", "director"))
        self.assertEqual(sum(event["kind"] == "probe.unsound" for event in self.office.events()), 1)
        path = self.write("r.md", "Read the diff.\n" + self.dimensions(stability="n/a - a document"),
                          self.root / "out" / "rev")
        self.ok("next", "--agent", "rev")
        refused = self.refused("review", "--agent", "rev", task, "--verdict", "approve", "--file", path)
        self.assertIn("Stability: the delivery's probes flagged it", refused)

    def test_a_run_that_is_not_sound_is_checked_against_the_branch_as_it_is_now(self) -> None:
        task = self.new_task(paths=("docs/design/frame.json",))
        self.ok("next", "--agent", "des")
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 10.2}) + "\n", self.worktree("des"))
        # Meanwhile the branch moves on in what the probe watches: the task's base keeps its own baseline, and
        # the head is no longer measured for the task's values.
        other = self.new_task(title="Another note", paths=("docs/design/b/**",))
        self.ok("next", "--agent", "des2")
        self.write("docs/design/b/note.md", "# A note\n", self.worktree("des2"))
        code, text = self.hand(other, "des2")
        self.assertEqual(code, 0, text)
        self.ok("next", "--agent", "rev")
        self.review("rev", other)
        self.ok("merge", other)
        measured = self.baselines()
        with self.weather(validation=["the device was removed: another process holds its memory"]):
            code, text = self.hand(task)
        # Whether a run ends well is asked of the branch as it is now, whatever the values are compared with.
        self.assertEqual(code, 0, text)
        self.assertIn("does not pass probe `frame` itself", text)
        self.assertIn("not held against this change", text)
        self.assertEqual(self.baselines(), measured, "a branch that is not sound leaves no baseline")
        self.assertEqual(board.probe_flags(self.task(task)), ["stability"])

    def test_the_director_hears_once_what_the_branch_itself_lacks(self) -> None:
        task = self.change(ms=10.2)
        with mock.patch.object(probes, "beyond", return_value=["`trace` is not in the report (frames.*.x)"]):
            self.assertEqual(self.hand(task)[0], 0)
            self.review("rev", task, verdict="changes")
            self.ok("next", "--agent", "des")
            self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 10.3}) + "\n", self.worktree("des"))
            self.assertEqual(self.hand(task)[0], 0)  # the same head is measured again
        self.assertEqual(self.baselines(), 2)
        self.assertEqual(sum(event["kind"] == "probe.limits" for event in self.office.events()), 1)
        told = self.ok("inbox", "--agent", "director")
        self.assertEqual(told.count("`trace` is not in the report"), 1, told)
        self.assertIn("No change is held to these until the branch, or the probe's definition", told)

    def test_a_gate_the_machine_could_not_run_is_nobodys_fault(self) -> None:
        task = self.change(ms=10.2)
        with mock.patch.dict("os.environ", {"AIR_CREW_SESSION": "des", "AIR_CREW_AGENT": "des"}):
            self.assertIn("is handed in", self.ok("deliver", "--agent", "des", "--report", self.report("des", task)))
        busy = store.Unavailable("no GPU after 3600 s (held by another session)")
        with mock.patch.object(gates, "gate", side_effect=busy):
            notes = launch.settle_hand_ins(self.office, "des")
        self.assertIn("its gate could not run", notes[0])
        parked = self.task(task)
        self.assertEqual(parked["status"], "blocked")  # for the director: a session would mend nothing
        self.assertTrue(parked["handIn"], "the delivery stays handed in")
        self.assertIn("its gate could not run: no GPU after 3600 s", self.ok("inbox", "--agent", "director"))
        self.assertEqual(launch.outcome(self.office, "des", task, "claim", self.task(task))[1], True)
        self.ok("unblock", task, "--agent", "director", "--note", "the GPU is free again")
        self.assertEqual(self.task(task)["status"], "doing")
        notes = launch.settle_hand_ins(self.office, "des")  # gated before any session is spent
        self.assertIn("the gate passed, delivered", notes[0])
        self.assertEqual(self.task(task)["status"], "delivered")
        # And a merge the machine cannot measure is refused for now, not sent back to its author.
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        lines: list[str] = []
        with mock.patch.object(probes, "before_merge", side_effect=busy):
            done = loop.merge_tasks(self.office, "director", [{"id": task}], say=lines.append)
        self.assertEqual(done["refused"], {task: "no GPU after 3600 s (held by another session)"})
        self.assertEqual(self.task(task)["status"], "approved")
        self.assertIn("merged", self.ok("merge", task))

    def test_a_failed_gates_note_is_no_progress_of_a_later_session(self) -> None:
        task = self.change(ms=16.0)
        with mock.patch.dict("os.environ", {"AIR_CREW_SESSION": "des", "AIR_CREW_AGENT": "des"}):
            self.ok("deliver", "--agent", "des", "--report", self.report("des", task))
        before = self.task(task)
        launch.settle_hand_ins(self.office, "des")
        text, moved = launch.outcome(self.office, "des", task, "claim", before)
        self.assertIn("the gate after the session failed", text)
        self.assertTrue(moved)
        # The next session ends without a hand-in, although it looked at its tree (`crew gate` leaves a record
        # as well): the note of the last gate is still there, and says nothing of this session.
        before = self.task(task)
        records = len(list((self.office.task_dir(task) / "gate").glob("*.json")))
        self.crew("gate", "--agent", "des", "--static")
        self.assertGreater(len(list((self.office.task_dir(task) / "gate").glob("*.json"))), records)
        text, moved = launch.outcome(self.office, "des", task, "continue", before)
        self.assertEqual((text, moved), ("no delivery", False))

    def test_a_file_moved_out_of_what_a_probe_watches_is_a_change_of_it(self) -> None:
        repo = self.office.repo("engine")
        probe = probes.definitions(repo)[0]
        old = git("rev-parse", "HEAD", cwd=self.repo)
        git("mv", "docs/design/frame.json", "tools/frame.json", cwd=self.repo)
        git("commit", "-q", "-m", "Move the frame's description", cwd=self.repo)
        new = git("rev-parse", "HEAD", cwd=self.repo)
        self.assertTrue(probes.watched_change(repo, probe, old, new))
        # A note left beside the baselines is no baseline.
        root = probes.baseline_root(self.office, repo, probe)
        root.mkdir(parents=True, exist_ok=True)
        (root / "unsound-0123456789ab").write_text("a note\n", encoding="utf-8")
        self.assertEqual(probes.stored(self.office, repo, probe), [])

    def test_a_merge_that_breaks_a_probe_is_sent_back(self) -> None:
        task = self.change(ms=10.2)
        self.assertEqual(self.hand(task)[0], 0)
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        # Meanwhile the integration branch gets a renderer that cannot take the note's setting: each branch
        # passes alone, the merged tree leaves a dump. (The tools task's own gate runs no probe: the probe
        # does not watch its file.)
        other = self.new_task(role="tools", title="A renderer that crashes", paths=("tools/render.py",))
        self.ok("next", "--agent", "tool")
        fragile = RENDER.replace('if spec.get("dump"):', 'if spec.get("dump") or spec["ms"] > 10.1:')
        self.write("tools/render.py", fragile, self.worktree("tool"))
        self.assertEqual(self.hand(other, "tool")[0], 0)
        self.ok("next", "--agent", "rev")
        self.review("rev", other)
        self.ok("merge", other)
        text = self.refused("merge", task)
        self.assertIn("the merged tree fails `probe frame`", text)
        self.assertEqual(self.task(task)["status"], "changes")

    def test_a_merge_holds_a_task_to_what_it_keeps_as_it_is(self) -> None:
        task = self.change(strict=("picture",), ms=10.2)
        self.assertEqual(self.hand(task)[0], 0)
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        # Meanwhile the renderer learns to shade by the frame's time: each branch alone renders the picture
        # of before, the merged tree another one.
        other = self.new_task(role="tools", title="A shade that follows the time", paths=("tools/render.py",))
        self.ok("next", "--agent", "tool")
        shaded = RENDER.replace('shade = spec.get("shade", 100)',
                                'shade = spec.get("shade", 100) + (40 if spec["ms"] > 10.1 else 0)')
        self.assertNotEqual(shaded, RENDER)
        self.write("tools/render.py", shaded, self.worktree("tool"))
        self.assertEqual(self.hand(other, "tool")[0], 0)
        self.ok("next", "--agent", "rev")
        self.review("rev", other)
        self.ok("merge", other)
        text = self.refused("merge", task)
        self.assertIn("the merged tree fails `probe frame`", text)
        self.assertIn("this task keeps the picture as it is", text)
        self.assertEqual(self.task(task)["status"], "changes")

    def test_a_branch_that_does_not_pass_a_probe_itself_is_not_held_against_a_merge(self) -> None:
        task = self.change(ms=10.2)
        self.assertEqual(self.hand(task)[0], 0)
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        with self.weather(validation=["the device was removed: another process holds its memory"]):
            merged = self.ok("merge", task)
        self.assertIn("does not pass probe `frame` itself", merged)
        self.assertIn("the merge is not held to it", merged)
        self.assertEqual(self.task(task)["status"], "merged")
        self.assertIn("does not pass probe `frame` itself", self.ok("inbox", "--agent", "director"))
        repo = self.office.repo("engine")  # and nothing unsound became a baseline
        self.assertNotEqual(probes.stored(self.office, repo, probes.definitions(repo)[0])[0]["commit"], repo.head())

    def test_probe_runs_them_on_demand(self) -> None:
        self.assertIn("frame: the test frame", self.ok("probe", "--agent", "des", "--list"))
        self.new_task()
        self.ok("next", "--agent", "des")
        self.assertIn("No probe is called for", self.ok("probe", "--agent", "des"))
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 12.0}) + "\n", self.worktree("des"))
        text = self.ok("probe", "--agent", "des")
        self.assertIn("| frame time | performance | 12 ms | 10 ms | +20.0% | WORSE |", text)
        self.assertIn("PASS; flagged: performance", text)
        self.assertIn("| frame | picture | rmse 0 | its picture | - | same |", text)
        self.assertNotIn("picture of `frame`", text)  # a picture that did not move is not one to look at

    def test_a_worktree_of_a_persons_session_is_the_one_measured(self) -> None:
        self.new_task()
        self.ok("next", "--agent", "des")  # its own tree is another one, and nothing in it has changed
        tree = self.base / "topic"
        git("worktree", "add", "-q", "-b", "topic", str(tree), "main", cwd=self.repo)
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 12.0}) + "\n", tree)
        os.chdir(tree)
        try:
            for caller in ((), ("--agent", "des")):  # nobody has to say who they are there
                text = self.ok("probe", *caller)
                self.assertIn("| frame time | performance | 12 ms | 10 ms | +20.0% | WORSE |", text)
                self.assertIn("/probes/topic/frame", text)  # another session's files lie beside these
        finally:
            os.chdir(self.repo)
        self.assertIn("who is asking?", self.refused("probe"))  # the checkout's build tree is the person's
        self.assertIn("No probe is called for", self.ok("probe", "--agent", "des"))

    def test_a_sessions_own_gate_leaves_the_probes_to_the_gate_after_it(self) -> None:
        task = self.change(ms=16.0)
        with mock.patch.dict("os.environ", {"AIR_CREW_SESSION": "des", "AIR_CREW_AGENT": "des"}):
            text = self.ok("gate", "--agent", "des")
            self.assertIn("The probes of these files did not run here", text)
            self.assertEqual(gates.last_record(self.office, task)["probes"], "skipped")
            handed = self.ok("deliver", "--agent", "des", "--report", self.report("des", task))
            self.assertIn("is handed in", handed)  # not delivered on the strength of a gate without its probes

    def test_a_slow_probe_runs_for_high_risk_tasks_only(self) -> None:
        repo = self.office.repo("engine")
        changed = ["docs/design/frame.json"]
        self.assertEqual([probe["name"] for probe in probes.wanted(repo, changed)], ["frame"])
        self.assertEqual([probe["name"] for probe in probes.wanted(repo, changed, risk="high")], ["frame", "slow"])
        self.assertEqual([probe["name"] for probe in probes.wanted(repo, changed, ["slow"])], ["slow"])
        self.assertEqual(probes.wanted(repo, ["tools/x.py"], risk="high"), [])
        self.assertIn("no probe absent", self.refused("probe", "--agent", "des", "absent"))
        task = self.change(ms=10.2)
        self.assertEqual(self.hand(task)[0], 0)
        ran = [data["name"] for data in probes.evidence(gates.last_record(self.office, task)["steps"])]
        self.assertEqual(ran, ["frame"])
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        self.ok("merge", task)
        risky = self.new_task(title="A risky note", risk="high")
        self.ok("next", "--agent", "des2")
        self.write("docs/design/frame.json", json.dumps({**BASE, "ms": 10.3}) + "\n", self.worktree("des2"))
        self.assertEqual(self.hand(risky, "des2")[0], 0)
        ran = [data["name"] for data in probes.evidence(gates.last_record(self.office, risky)["steps"])]
        self.assertEqual(ran, ["frame", "slow"])
        # A probe that only asks for a sound run has nothing a baseline would be compared with.
        measured = {event["probe"] for event in self.office.events() if event["kind"] == "probe.baseline"}
        self.assertEqual(measured, {"frame"})

    def test_another_definition_is_another_baseline(self) -> None:
        repo = self.office.repo("engine")
        probe = probes.definitions(repo)[0]
        changed = {**probe, "repeat": 3}
        self.assertNotEqual(probes.digest(probe), probes.digest(changed))
        self.assertEqual(probes.digest(probe), probes.digest({**probe, "about": "other words", "when": ["x/**"]}))

    def test_a_baseline_stays_while_nothing_the_probe_watches_changes(self) -> None:
        repo = self.office.repo("engine")
        probe = probes.definitions(repo)[0]
        entry = probes.measure_baseline(self.office, repo, probe)
        self.carry("tool", self.new_task(role="tools", title="A tool", paths=("tools/x.py",)), {"tools/x.py": "x = 1\n"})
        repo = self.office.repo("engine")
        self.assertNotEqual(repo.head(), entry["commit"])
        self.assertEqual(probes.find_baseline(self.office, repo, probe, repo.head())["commit"], entry["commit"])
        self.carry("des", self.new_task(), {"docs/design/other.md": "# Other\n"})
        repo = self.office.repo("engine")
        found = probes.find_baseline(self.office, repo, probe, repo.head())
        self.assertEqual(found["commit"], repo.head())  # the merge measured it again: the probe watches docs/design

    def test_baselines_kept_in_one_second_stay_in_order(self) -> None:
        """Stamps keep seconds: a merge that measured the integration branch and then the merged tree in one
        second gave back the older baseline as the newest, now and then (test_the_baseline_follows_the_merges)."""
        repo = self.office.repo("engine")
        probe = probes.definitions(repo)[0]
        result = {"values": {"frame time": 10.0}, "files": {}}
        with mock.patch.object(probes, "stamp", lambda: "2026-12-20T01:00:00+08:00"):
            for commit in ("f" * 40, "0" * 40, "8" * 40):  # their folders list in another order than they came
                probes.keep_baseline(self.office, repo, probe, commit, result)
        self.assertEqual([entry["commit"][0] for entry in probes.stored(self.office, repo, probe)], ["8", "0", "f"])


class Rubric(CrewCase):
    """A review judges a delivery in every dimension the crew names."""

    def delivered(self) -> str:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        self.brief = self.ok("next", "--agent", "rev")
        return task

    def give(self, task: str, verdict: str, text: str) -> tuple[int, str]:
        path = self.write("review.md", text, self.root / "out" / "rev")
        return self.crew("review", "--agent", "rev", task, "--verdict", verdict, "--file", path)

    def test_the_brief_names_the_dimensions(self) -> None:
        self.delivered()
        brief = self.brief
        for title in ("Logic", "Tests", "Performance", "Picture", "Memory", "Stability", "Contract"):
            self.assertIn(f"- **{title}**:", brief)
        self.assertIn("`Title: ok - what you checked and found`", brief)

    def test_a_review_without_its_dimensions_is_refused(self) -> None:
        task = self.delivered()
        code, text = self.give(task, "approve", "It looks fine to me, all of it, every line.\n")
        self.assertNotEqual(code, 0)
        self.assertIn("the review is incomplete", text)
        self.assertIn("Logic: no line", text)
        self.assertIn("Stability: no line", text)
        lines = self.dimensions().replace("Memory: ok - checked against the brief and the diff\n", "")
        code, text = self.give(task, "approve", lines)
        self.assertNotEqual(code, 0)
        self.assertIn("Memory: no line", text)
        self.assertNotIn("Logic: no line", text)
        self.assertEqual(self.task(task)["status"], "delivered")

    def test_a_finding_and_an_approval_do_not_go_together(self) -> None:
        task = self.delivered()
        text = "F1: docs/design/note.md:1: the note does not say what it is for.\n" + self.dimensions(
            logic="finding F1")
        code, refused = self.give(task, "approve", text)
        self.assertNotEqual(code, 0)
        self.assertIn("F1: a finding and the verdict approve do not go together", refused)
        code, refused = self.give(task, "approve", "The note says too little.\n" + self.dimensions(logic="finding F1"))
        self.assertNotEqual(code, 0)
        self.assertIn("Logic: a finding there and the verdict approve do not go together", refused)
        code, done = self.give(task, "changes", text)
        self.assertEqual(code, 0, done)
        self.assertEqual(self.task(task)["status"], "changes")

    def test_lines_may_be_list_items_or_bold(self) -> None:
        task = self.delivered()
        text = "\n".join(f"- **{title}**: ok - read the diff" for title in
                         ("Logic", "Tests", "Stability", "Contract")) + "\n"
        text += "Performance: n/a - a document\n* Picture: N/A - a document\nMemory: n/a - a document\n"
        code, done = self.give(task, "approve", text)
        self.assertEqual(code, 0, done)
        self.assertEqual(self.task(task)["status"], "approved")


if __name__ == "__main__":
    unittest.main()
