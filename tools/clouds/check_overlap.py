"""Check that eroded foreground cells leave the distant bank visible.

Run from the repository root with Release aircli and the DXIL shaders built.
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np


OUT = Path("out/cloud-overlap")


def render(steps, segments=False, stratocumulus=False):
    mode = "stratocumulus" if stratocumulus else "segment" if segments else "overlap"
    image = OUT / f"{mode}-{steps}.ppm"
    # Freeze the wind as the edge of a mixed cell crosses the right-hand bank.
    camera = "-7936.9839,1680.2140,1215.4604,-7936.4912,1680.2284,1216.3306,40"
    if stratocumulus:
        # Look along the inversion through the gaps between two nearby banks.
        camera = "0,1840,0,-64.12218,1833.02435,-76.41784,20"
    args = ["build/apps/aircli/Release/aircli.exe", "render", "--backend", "d3d12",
            "--shaders", "build/shaders", "--features", "raytracing,tonemap",
            "--scene", "cumulus_golden", "--camera", camera,
            "--set", "raytracing.accumulate=0", "--set", "raytracing.cloudMarch=2",
            "--set", "raytracing.cloudTime=75", "--set", "raytracing.cloudWindStep=0",
            "--set", f"raytracing.cloudNeuralSegments={int(segments)}",
            "--set", f"raytracing.cloudSteps={steps}", "--set", "raytracing.spp=1",
            "--width", "800", "--height", "374", "--frames", "16",
            "--no-validation", "--output", str(image)]
    if stratocumulus:
        args += ["--clouds-stratocumulus", "--clouds", "0.89,840,2690,12,15,0,1.24,0.022"]
    with image.with_suffix(".log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    with image.open("rb") as f:
        if (f.readline().strip(), f.readline().split(), f.readline().strip()) != (
                b"P6", [b"800", b"374"], b"255"):
            raise ValueError("Expected an 800 x 374 RGB PPM")
        return np.fromfile(f, dtype=np.uint8).reshape(374, 800, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--segments", action="store_true", help="Test the learned segment integrator")
    mode.add_argument("--stratocumulus", action="store_true", help="Test the editor's stratocumulus layer")
    options = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    normal, reference = (render(steps, **vars(options)) for steps in (96, 512))
    # Ignore isolated subpixel differences. A prematurely truncated ray leaves
    # large connected regions of sky in the middle of the distant bank.
    difference = np.abs(normal.astype(np.int16) - reference).max(axis=2)
    missing = np.mean(difference > 30)
    print(f"Pixels differing by more than 30 levels: {missing:.3%}")
    if missing > 0.001:
        raise RuntimeError(f"Cloud overlap regression. Compare the two frames in {OUT}.")
