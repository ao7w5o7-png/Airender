"""Check height fog from above the clouds with the Release aircli and DXIL shaders."""
from pathlib import Path
import subprocess

import numpy as np

from check_motion import read_ppm


def capture(out, fog):
    image = out / ("fog.ppm" if fog else "clear.ppm")
    # No upscaler or auto exposure. Fog must get the depth of the bank even
    # when a denoiser has not requested a cloud depth guide.
    args = ["build/apps/aircli/Release/aircli.exe", "render", "--backend", "d3d12",
            "--shaders", "build/shaders", "--features", "pathtracer,tonemap", "--scene", "cumulus",
            "--width", "944", "--height", "572", "--frames", "28", "--ev", "14.5",
            "--camera", "-32668.564,5728.231,-36819.957,-35808.4105,4578.5768,-40537.4372,60",
            "--sun", "38,150", "--clouds", "0.79,1200,3200,12,-29,0.77,0.65,0.05",
            "--cirrus", "0.21,7120,1", "--fog", "0.01,0,25,0.95,0.6,0.5" if fog else "off",
            "--set", "pathtracer.spp=1", "--set", "pathtracer.accumulate=0",
            "--set", "pathtracer.hybrid=1", "--set", "pathtracer.cloudTime=1100",
            "--set", "pathtracer.cloudWindStep=0", "--no-validation", "--output", str(image)]
    with image.with_suffix(".log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    return read_ppm(image)


def check(clear, fog):
    # The strip below the horizon looks through empty froxels into the layer.
    # Bright cloud tops are in front of it. The darker gaps should show fog.
    reference, result = (rgb @ [0.2126, 0.7152, 0.0722] for rgb in (clear, fog))
    horizon = result[179:200].mean()
    bank = reference[250:] > 180
    gaps = reference[250:] < 80
    if min(bank.sum(), gaps.sum()) < 1000:
        raise RuntimeError("Expected both cloud tops and clear gaps in the reference.")
    difference = np.abs(result[250:] - reference[250:])
    print(f"Horizon luma {horizon:.1f}, mean change on tops {difference[bank].mean():.1f}, "
          f"in gaps {difference[gaps].mean():.1f}")
    if horizon < 50 or difference[bank].mean() > 10 or difference[gaps].mean() < 5:
        raise RuntimeError("Height fog lost its lighting, covered the bank, or disappeared.")
    # A depth switch at half coverage cuts a contour through a smooth fringe.
    # Count only jumps newly introduced by fog, in both screen directions.
    jumps = 0
    for axis in (0, 1):
        smooth = np.abs(np.diff(reference[250:], axis=axis)) < 5
        sharp = np.abs(np.diff(result[250:], axis=axis)) > 20
        jumps += np.count_nonzero(smooth & sharp)
    print(f"Sharp steps introduced by fog on smooth edges {jumps}")
    if jumps > 100:
        raise RuntimeError("Height fog cut hard edges into translucent clouds.")


if __name__ == "__main__":
    directory = Path("out/cloud-height-fog")
    directory.mkdir(parents=True, exist_ok=True)
    check(capture(directory, False), capture(directory, True))
