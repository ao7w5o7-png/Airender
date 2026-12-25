"""Run lighting workflow tests without a GPU or downloaded scenes."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lighting import harness as h

MATERIALS = h.HERE / "examples/materials.json"
ARCADE = h.HERE / "examples/arcade.json"


class LightingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_look_is_separate_from_binding(self):
        a = h.plan(ARCADE)
        b = h.plan(MATERIALS, compare_air=True)
        self.assertEqual(a["standard"], b["standard"])
        self.assertNotEqual(a["look"], b["look"])
        self.assertEqual(len(b["jobs"]), 1)
        args = b["jobs"][0]["args"]
        self.assertNotIn("--sun", args)
        self.assertNotIn("--model", args)
        self.assertIn("raytracing.fog=0", args)
        self.assertIn("exposure.local=0", args)
        alt = self.root / "other.json"
        h.write(alt, dict(a["binding"], look=str(h.HERE / "looks/material-study.json")))
        self.assertEqual(h.plan(alt)["jobs"], a["jobs"])

    def test_pairs_hold_everything_except_air(self):
        jobs = h.plan(ARCADE, compare_air=True)["jobs"]
        self.assertEqual(len(jobs), 16)
        self.assertEqual(len({job["key"] for job in jobs}), len(jobs))
        for main, ref in zip(jobs[::2], jobs[1::2]):
            a = main["args"].copy()
            a[a.index("--fog") + 1] = "off"
            a[a.index("raytracing.fog=2")] = "raytracing.fog=0"
            self.assertEqual(a, ref["args"])
            self.assertTrue(ref["control"])

    def test_selection_and_validation(self):
        self.assertEqual(len(h.plan(ARCADE, view="return", state="evening", frames=5)["jobs"]), 1)
        for bad in ({"frames": 0}, {"state": "missing"}, {"view": "../other"}):
            with self.assertRaises(ValueError):
                h.plan(ARCADE, **bad)
        for patch in ({"id": "../bad"}, {"camera": [0] * 7}, {"regions": {"floor": [0, 1, 1, 0]}},
                      {"checks": [{"rule": "R4", "region": "missing", "metric": "mean", "max": 8}]}):
            data = h.read(MATERIALS)
            data["look"] = str(h.HERE / "looks/material-study.json")
            data["views"][0].update(patch)
            path = self.root / "study.json"
            h.write(path, data)
            with self.assertRaises(ValueError):
                h.plan(path)

    def test_json_and_states(self):
        for raw in ('{"spp":1,"spp":2}', '{"ev":NaN}', '{"ev":Infinity}'):
            path = self.root / "bad.json"
            path.write_text(raw)
            with self.assertRaises(ValueError):
                h.read(path)
        for patch in ({"ev": False}, {"multiple": 1}, {"contrast": [1, 2]}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                h.check_state(dict(h.read(MATERIALS)["states"][0], **patch))

    def test_check_limits_are_local(self):
        areas = {"a": {"mean": 180}, "b": {"mean": 165}}
        check = {"rule": "R4", "metric": "mean", "region": "b", "against": "a", "max": 15}
        rows = h.evaluate(areas, [check, dict(check, max=14)])
        self.assertEqual([(r["value"], r["flag"]) for r in rows], [(15, False), (15, True)])
        self.assertEqual(h.evaluate(areas, []), [])

    def test_display_metrics(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow required for image measurements")
        image = Image.new("RGB", (2, 1))
        image.putpixel((1, 0), (255, 0, 0))
        stats = h.measure(image, {"left": [0, 0, 0.5, 1]})
        self.assertEqual(stats["left"]["mean"], 0)
        self.assertEqual(stats["frame"]["p99"], 54)
        self.assertEqual(stats["frame"]["clipped"], 0.5)

    def material_fixture(self):
        plan = h.plan(MATERIALS, frames=1)
        spec, job = plan["binding"], plan["jobs"][0]
        params = {f: {} for f in h.FEATURES}
        for i, token in enumerate(job["args"]):
            if token == "--set":
                name, value = job["args"][i+1].split("=")
                f, k = name.split(".")
                params[f][k] = {"value": float(value)}
        report = dict(scene=spec["scene"], passed=True, errors=[], backend="D3D12", width=512, height=512,
                      frames=[{"validationErrors": []}], finalCamera="0,1,3.8,0,1,2.8,39.6",
                      features=[dict(name=f, parameters=params[f], status={}) for f in h.FEATURES])
        report["features"][0]["status"] = {"accumulatedSamples": spec["spp"]}
        report["features"][1]["status"] = {"applied": False, "adapting": False}
        return plan, report

    def test_readback_and_drift(self):
        plan, report = self.material_fixture()
        spec, job = plan["binding"], plan["jobs"][0]
        camera = spec["views"][0]["camera"]
        reading = h.verify(report, job, spec, camera)
        self.assertIsNone(reading["ev"])
        self.assertEqual(reading["fog"], "off")
        for change in ({"scene": "different"}, {"passed": False}, {"errors": ["bad frame"]},
                       {"finalCamera": "0,1,3.8,0,1,2.8,50"}, {"frames": []}):
            with self.assertRaises(ValueError):
                h.verify(dict(report, **change), job, spec, camera)

    def test_capture_outputs(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow required for capture")
        study, readback = self.material_fixture()
        out = self.root / "captures"
        key = study["jobs"][0]["key"]

        def render(args, **kwargs):
            Image.new("RGB", (512, 512)).save(args[args.index("--output") + 1])
            h.write(Path(args[args.index("--report") + 1]), readback)
            return h.subprocess.CompletedProcess(args, 0)

        with patch.object(h.subprocess, "run", side_effect=render):
            h.capture(study, MATERIALS, self.root, out)
        self.assertEqual({p.name for p in out.iterdir()},
                         {"plan.json", "study.json", f"{key}.png", f"{key}.json", f"{key}.log"})
        self.assertEqual(h.read(out / "study.json")["jobs"][0]["image"], f"{key}.png")


if __name__ == "__main__":
    unittest.main()
