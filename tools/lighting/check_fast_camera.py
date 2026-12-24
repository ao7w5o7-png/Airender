"""Checks what a camera that moves fast shows: dots of light, and parts new in view that are too dark or too bright.

Still and slowly moving cameras pass where a fast one fails: a turn brings a strip into view every frame whose
histories are empty and whose radiance cache cells know nothing. Every case renders a move and then a still camera
where it ended, at the editor's settings with a fixed exposure, and measures the move's last frame against it:

  dots  pixels brighter than all around them, and than all the still camera shows there;
  darkest, brightest  the light of the picture's tiles over the still camera's (1: the same).

Run on a machine with a GPU, through the crew's queue where others use it, with a release build of aircli:

    python3 tools/air.py crew gpu -- python3 tools/lighting/check_fast_camera.py --out OUT [CASE ...]

Exits 1 where a case is out of its bounds. `--set NAME=VALUE` and `--shaders DIR` compare settings and shader builds.
Pictures and reports go to OUT, outside the source tree. NumPy is required. See docs/playbooks/rendering.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHAIN = "pathtracer,nrd,taa,exposure,tonemap"
SETTINGS = ("pathtracer.accumulate=0", "pathtracer.spp=1", "pathtracer.hybrid=1", "exposure.autoExposure=0",
            "exposure.local=0")
SIZE = (1920, 1080)
STILL = 8     # frames before the move: the histories fill
MOVING = 24   # frames of the move
SETTLED = 64  # frames of the still camera at its end
STANDS_OUT = 25  # levels of 255 a dot is brighter by
TILES = (6, 8)

UNDER = "0,-1.2,-34,0,-1.35,-35,51.6"

# A case: the scene's arguments, the move (aircli's --camera-motion, a frame: right, up, forward in metres, yaw and
# pitch in degrees), and the dots it may show (sponza's edges and foliage alias a little in motion).
CASES = {
    "sea-turn": (["--scene", "still_sea", "--clouds", "0.35"], "0,0,0,-2.5,0", 4),
    "sea-flight": (["--scene", "still_sea", "--clouds", "0.35"], "0,-0.01,0.12,0,0", 4),
    # In the water, over the sand: a still camera too (its dots flash, so that the two pictures' differ), a turn and a
    # flight. The turn shows 37 on the surface seen from below.
    "under-still": (["--scene", "still_sea", "--clouds", "0.35", "--camera", UNDER], "0,0,0,0,0", 20),
    "under-turn": (["--scene", "still_sea", "--clouds", "0.35", "--camera", UNDER], "0,0,0,-2.5,0", 60),
    "under-flight": (["--scene", "still_sea", "--clouds", "0.35", "--camera", UNDER], "0,0.015,0.12,0,0", 20),
    "sponza-turn": (["--scene", "sponza"], "0,0,0,2.5,0", 60),
    "sponza-flight": (["--scene", "sponza"], "0,0,0.12,0,0", 400),
}
LIGHT_RANGE = (0.75, 1.33)  # of the still camera's


def read(path: Path) -> np.ndarray:
    data = np.fromfile(path, np.uint8)
    width, height = map(int, data[:32].tobytes().split(b"\n", 3)[1].split())
    return data[len(data) - width * height * 3:].reshape(height, width, 3)


def luma(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def linear(image: np.ndarray) -> np.ndarray:
    c = image.astype(np.float32) / 255
    return luma(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def widest(y: np.ndarray, reach: int) -> np.ndarray:
    """The largest value within `reach` pixels of each, the picture's edges repeated."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (reach, reach)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, pad, mode="edge"), 2 * reach + 1, axis)
        y = windows.max(-1)
    return y


def dots(frame: np.ndarray, still: np.ndarray) -> int:
    """Pixels over the median of their 5 x 5, and over all the still picture has within 3 pixels."""
    rows, columns = np.nonzero(frame - widest(still, 3) > STANDS_OUT)
    if len(rows) == 0:
        return 0
    padded = np.pad(frame, 2, mode="edge")
    around = np.stack([padded[rows + j, columns + i] for j in range(5) for i in range(5)])
    return int(np.count_nonzero(frame[rows, columns] - np.median(around, 0) > STANDS_OUT))


def tiles(light: np.ndarray) -> np.ndarray:
    return np.array([[t.mean() for t in np.array_split(row, TILES[1], 1)]
                     for row in np.array_split(light, TILES[0], 0)])


def score(moved: np.ndarray, still: np.ndarray) -> dict[str, float]:
    there = tiles(linear(still))
    ratio = tiles(linear(moved)) / np.maximum(there, 1e-4)
    lit = ratio[there > 0.05 * there.max()]  # (a black tile's ratio says nothing)
    return {"dots": dots(luma(moved), luma(still)), "darkest": float(lit.min()), "brightest": float(lit.max())}


def passes(result: dict[str, float], allowed: int) -> bool:
    return (result["dots"] <= allowed and result["darkest"] >= LIGHT_RANGE[0]
            and result["brightest"] <= LIGHT_RANGE[1])


def command(args, scene: list[str], frames: int, output: Path) -> list[str]:
    line = [str(args.aircli), "render", "--backend", "d3d12", "--no-validation", "--shaders", str(args.shaders),
            "--width", str(SIZE[0]), "--height", str(SIZE[1]), "--render-scale", "0.67", "--features", CHAIN, *scene,
            "--frames", str(frames), "--output", str(output), "--report", str(output.with_suffix(".json"))]
    for setting in (*SETTINGS, *args.set):
        line += ["--set", setting]
    return line


def render(line: list[str], output: Path) -> None:
    with open(output.with_suffix(".log"), "w", encoding="utf-8") as log:
        code = subprocess.run(line, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0 or not output.exists():
        raise RuntimeError(f"{output.stem}: aircli exited with {code}, see {output.with_suffix('.log')}")


def run(args, name: str) -> dict[str, float]:
    scene, move, _ = CASES[name]
    moving = args.out / f"{name}.ppm"
    render([*command(args, scene, STILL + MOVING, moving), "--camera-motion", f"{move},{MOVING},{STILL}"], moving)
    end = json.loads(moving.with_suffix(".json").read_text(encoding="utf-8"))["finalCamera"]
    held = args.out / f"{name}-still.ppm"
    at = scene.index("--camera") if "--camera" in scene else len(scene)
    render(command(args, [*scene[:at], *scene[at + 2:], "--camera", end], SETTLED, held), held)
    return score(read(moving), read(held))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=f"of {', '.join(CASES)} (default: all)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aircli", type=Path, help="default: the release build's")
    parser.add_argument("--shaders", type=Path, default=ROOT / "build/shaders")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args(arguments)
    unknown = [name for name in args.cases if name not in CASES]
    if unknown:
        parser.error(f"no such case: {', '.join(unknown)}")
    program = "aircli.exe" if sys.platform == "win32" else "aircli"
    args.aircli = (args.aircli or ROOT / "build/apps/aircli/Release" / program).resolve()
    args.out, args.shaders = args.out.resolve(), args.shaders.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{'case':14s} {'dots':>6s} {'darkest':>8s} {'brightest':>9s}")
    good = True
    for name in args.cases or CASES:
        result = run(args, name)
        fine = passes(result, CASES[name][2])
        good &= fine
        print(f"{name:14s} {result['dots']:6d} {result['darkest']:8.2f} {result['brightest']:9.2f}  "
              f"{'ok' if fine else 'FAIL'}", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
