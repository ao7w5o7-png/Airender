"""Check cirrus shadow stability and the order of the two cloud layers in flight.

Run from the repository root with Release aircli and the DXIL shaders built.
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from check_motion import read_ppm


def bank_luma(image):
    rgb = read_ppm(image)
    # This patch stays inside the sunlit bank on the left for the whole flight.
    return rgb[68:108, 86:182].mean(axis=(0, 1)) @ [0.2126, 0.7152, 0.0722]


def flight(out, shaders, cirrus):
    # At low sun the eye crosses a narrow cirrus shadow halfway along this
    # 1200 m path. Freeze both layers and exposure to isolate direct light.
    image = out / ("cirrus.ppm" if cirrus else "clear.ppm")
    args = ["build/apps/aircli/Release/aircli.exe", "render", "--backend", "d3d12",
            "--shaders", str(shaders), "--features", "raytracing,tonemap", "--scene", "cumulus",
            "--camera", "-41854.696,1930.7034,-36336.491,-38014.547,1209.757,-34795.874,60",
            "--camera-motion", "0,0,25,0,0,48,16", "--sun", "6.3,-22.7", "--ev", "14.5",
            "--clouds", "0.54,1289,3327,12,0,0.76,1,0.025", "--cirrus", "0.3,9000,1" if cirrus else "0",
            "--set", "raytracing.accumulate=0", "--set", "raytracing.cloudMarch=2",
            "--set", "raytracing.cloudTime=674.763", "--set", "raytracing.cloudWindStep=0",
            "--width", "480", "--height", "270", "--frames", "65", "--output-frames", "49",
            "--no-validation", "--output", str(image)]
    with image.with_suffix(".log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    frames = [image.with_suffix(f".{i:04d}.ppm") for i in range(16, 64)] + [image]
    return np.array([bank_luma(frame) for frame in frames])


def check_order(out, shaders):
    # A nearly opaque sheet hides any change to the bank below it when
    # looking down. Looking up, the same change must still be visible.
    for view, camera in [("down", "-32668.56,9690,-36819.96,-34000,900,-37750,36"),
                         ("up", "-32668.56,500,-36819.96,-34000,9200,-37750,36")]:
        images = []
        for coverage in ("0.79", "0.00001"):
            image = out / f"{view}-{coverage}.ppm"
            args = ["build/apps/aircli/Release/aircli.exe", "render", "--backend", "d3d12",
                    "--shaders", str(shaders), "--features", "raytracing,tonemap", "--scene", "cumulus",
                    "--width", "480", "--height", "270", "--frames", "29", "--ev", "14.5",
                    "--camera", camera, "--camera-motion", "8,0,0,0,0,20,8", "--sun", "38,150",
                    "--clouds", coverage + ",1200,3200,12,-29,0.77,0.65,0.05", "--cirrus", "1,7120,40",
                    "--set", "raytracing.spp=1", "--set", "raytracing.accumulate=0",
                    "--set", "raytracing.hybrid=1", "--set", "raytracing.cloudTime=1100",
                    "--set", "raytracing.cloudWindStep=0", "--fog", "off", "--no-validation",
                    "--output", str(image)]
            with image.with_suffix(".log").open("w") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
            images.append(read_ppm(image).astype(float))
        change = np.abs(images[0] - images[1]).mean()
        print(f"Looking {view}, change from the lower bank {change:.3f} display levels")
        if (view == "down" and change > 0.5) or (view == "up" and change < 3.0):
            raise RuntimeError(f"Incorrect cirrus occlusion looking {view}. Compare the frames in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/cloud-cirrus"))
    parser.add_argument("--shaders", type=Path, default=Path("build/shaders"))
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    clear, shaded = (flight(options.out, options.shaders, enabled) for enabled in (False, True))
    if clear.min() < 10:
        raise RuntimeError("The reference bank is too dark to measure.")
    # Divide out the changing view of the bank. Its own shadow varies slowly,
    # while applying the eye's shadow to the bank produces a deep local dip.
    ratio = shaded / clear
    dip = np.max(np.linspace(ratio[0], ratio[-1], len(ratio)) - ratio)
    print(f"Peak dimming {1 - ratio.min():.1%}, dip along the flight {dip:.1%}")
    if dip > 0.10 or ratio.min() > 0.99:
        raise RuntimeError(f"Unstable or missing cirrus shadows. Compare the flights in {options.out}.")
    check_order(options.out, options.shaders)
