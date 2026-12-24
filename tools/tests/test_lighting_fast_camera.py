"""CPU-only checks for the fast camera check."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import numpy as np
    from lighting import check_fast_camera as check
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    check = None
finally:
    sys.path.pop(0)


@unittest.skipIf(check is None, "requires NumPy")
class FastCamera(unittest.TestCase):
    def picture(self, level=100):
        return np.full((60, 80, 3), level, np.uint8)

    def test_a_bright_pixel_the_still_camera_does_not_show_is_a_dot(self):
        moved = self.picture()
        moved[30, 40] = moved[10, 70] = 200
        self.assertEqual(check.score(moved, self.picture())["dots"], 2)

    def test_detail_the_still_camera_shows_nearby_is_no_dot(self):
        moved, still = self.picture(), self.picture()
        moved[30, 40] = still[32, 38] = 200
        self.assertEqual(check.score(moved, still)["dots"], 0)

    def test_a_large_area_that_differs_is_light_and_no_dots(self):
        moved = self.picture()
        moved[:, 70:] = 40
        moved[:, :10] = 160
        result = check.score(moved, self.picture())
        self.assertEqual(result["dots"], 0)
        self.assertLess(result["darkest"], 0.2)
        self.assertGreater(result["brightest"], 2.0)
        self.assertFalse(check.passes(result, 0))

    def test_bounds(self):
        good = {"dots": 5, "darkest": 0.95, "brightest": 1.05}
        self.assertTrue(check.passes(good, 5))
        for name, value in (("dots", 6), ("darkest", 0.5), ("brightest", 3.0)):
            self.assertFalse(check.passes({**good, name: value}, 5))

    def test_a_case_renders_the_move_and_a_still_camera_where_it_ended(self):
        lines = []

        def render(line, output):
            lines.append(line)
            output.write_bytes(b"P6\n80 60\n255\n" + self.picture().tobytes())
            output.with_suffix(".json").write_text('{"finalCamera": "1,2,3,4,5,6,50"}')

        with tempfile.TemporaryDirectory() as out, patch.object(check, "render", render):
            args = Namespace(out=Path(out), aircli=Path("aircli"), shaders=Path("shaders"), set=["a.b=1"])
            result = check.run(args, "under-turn")
        self.assertTrue(check.passes(result, 0))
        move, still = lines
        self.assertEqual(move[move.index("--camera-motion") + 1], f"0,0,0,-2.5,0,{check.MOVING},{check.STILL}")
        self.assertNotIn("--camera-motion", still)
        self.assertEqual([still[i + 1] for i, a in enumerate(still) if a == "--camera"], ["1,2,3,4,5,6,50"])
        self.assertIn("a.b=1", still)


if __name__ == "__main__":
    unittest.main()
