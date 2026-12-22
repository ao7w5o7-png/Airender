"""CPU-only checks for the dynamic shadow benchmark."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shadows"))
try:
    import validate_dynamic as bench
    import numpy as np
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "PIL"):
        raise
    bench = None
finally:
    sys.path.pop(0)


@unittest.skipIf(bench is None, "requires NumPy and Pillow")
class DynamicShadows(unittest.TestCase):
    def test_shadow_changes_are_separate_from_surface_changes(self):
        before, after, hold = bench.STOP - 1, bench.STOP, bench.STOP + 1
        refs = {before: np.array([0, 1, 0, 0.25]), after: np.array([1, 0, 1, 0.75])}
        depth = {before: np.array([1, 1, 0.25, 1]), after: np.ones(4)}
        refs[hold], depth[hold] = refs[after], depth[after]
        regions = bench.masks(refs, depth)
        for i in (after, hold):
            for j, name in enumerate(("released", "covered", "uncovered", "penumbra")):
                np.testing.assert_array_equal(regions[i][name], np.arange(4) == j)
        err = {after: np.array([-0.5, 0.75, -0.25, 0.25]), hold: np.zeros(4)}
        stats = bench.statistics(err, regions, (after, hold))
        self.assertAlmostEqual(stats["released"]["rmse"], 0.5 / np.sqrt(2))
        self.assertEqual(stats["released"]["bias"], -0.25)

    def test_profile_counts_both_filters_once_per_gpu_frame(self):
        scopes = [dict(name="PathTracer.Hybrid" + name, ms=ms) for name, ms in
                  (("SunRays", 1), ("ShadowTemporal", 2), ("ShadowFilter", 3), ("ShadowFilter", 4))]
        gpu = dict(available=True, frame=bench.STOP, scopes=scopes)
        data = {"frames": [{"gpu": gpu}, {"gpu": dict(gpu, frame=bench.STOP + 1)}], "gpuProfile": gpu}
        result = bench.timings(data)
        self.assertEqual(result["frames"], 1)
        self.assertEqual(result["median_ms"]["sum"], 10)
        scopes.pop()
        with self.assertRaises(RuntimeError):
            bench.timings(data)

    def test_dynamic_protocol_checks_the_selected_scene_and_rig(self):
        pose = 8
        frames = [dict(frame=i, figures=dict(time=pose * bench.STEP, joints=7,
                      jitterX=0, jitterY=0, visible=1, skinnedVertices=0)) for i in range(128)]
        data = dict(passed=True, scene="custom.glb", width=bench.WIDTH, height=bench.HEIGHT,
                    frames=frames, features=[dict(parameters={})])
        bench.verify(data, "depth", pose, {}, scene="custom.glb", joints=7)
        with self.assertRaises(ValueError):
            bench.verify(data, "depth", pose, {}, scene="custom.glb", joints=8)
        with self.assertRaises(ValueError):
            bench.verify(data, "depth", pose, {}, scene="other.glb", joints=7)

    def test_dynamic_missing_asset_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(sys, "argv", ["dynamic", "reference", "--asset", str(Path(folder) / "absent.glb")]), \
                patch.object(bench, "render") as run, contextlib.redirect_stderr(io.StringIO()) as error, \
                self.assertRaises(SystemExit):
            bench.main()
        self.assertIn("fetch-scenes skinned", error.getvalue())
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
