"""Export point lighting or --segments records from the repo root with aircli built."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
SHADERS = Path("build/shaders")
OUT = Path("out/cloud-training")
CUMULUS = [
    ("10,144", "0.23,1200,5500,12,15,0.25"),
    ("35,220", "0.48,900,4200,12,60,0.5"),
    ("67,10", "0.30,1200,5700,12,21,0.8"),
    ("5,70", "0.35,500,3200,12,45,0.65"),
    ("22,308", "0.55,1200,5100,10,75,0.35"),
    ("50,90", "0.37,900,4300,9,10,0.5"),
    ("14,115", "0.43,950,4800,15,12,0.45"),  # held out
]
MARITIME = [
    ("31,72", "0.255,1090,5900,9.5,15,0.27,1.32,0.020"),
    ("9,310", "0.39,800,4900,13,25,0.52,1.24,0.025"),
    ("49,110", "0.33,1300,5500,12,20,0.47,1.05,0.033"),
    ("16,32", "0.48,950,5400,10,32,0.38,1.0,0.05"),
    ("23,180", "0.30,1050,5300,11,18,0.3,1.3,0.021"),  # held out
]
CONFIGS = CUMULUS + MARITIME


def sample_path(index):
    # Keep the base density (5), filtered sun probe (7) and height (9) together.
    return OUT / f"inscatter-probe-{index}.npy"


def prepare(segments=False, camera=False):
    target = (OUT / "rays" if camera else OUT / "segments" if segments else OUT) / "shaders"
    for stage in ("raytracing", "renderer"):
        (target / stage).mkdir(parents=True, exist_ok=True)
        for shader in (SHADERS / stage).glob("*.dxil"):
            shutil.copy2(shader, target / stage / shader.name)
    for f in SHADERS.glob("*.json"):
        shutil.copy2(f, target / f.name)
    manifest = json.loads((SHADERS / "manifest.json").read_text())
    entry = next(e for e in manifest["shaders"] if e["format"] == "dxil"
                 and Path(e["source"]).name == "CloudReconstruct.hlsl")
    output = target / entry["name"] / Path(entry["output"]).name
    source = "SampleCamera.hlsl" if camera else "SampleSegment.hlsl" if segments else "SampleLight.hlsl"
    subprocess.run([entry["compiler"], *entry["args"], str(HERE / source),
                    "-Fo", str(output)], check=True)
    return target


def export(index, shaders, segments=False, camera=None):
    sun, clouds = CONFIGS[index]
    folder = shaders.parent
    image = folder / "records.pfm"
    width, height = (1536, 768) if segments else (3072, 1024)
    if camera:
        width, height = 3072, 1536
    args = ["build/apps/aircli/Release/aircli.exe", "render", "--backend", "d3d12",
            "--shaders", str(shaders), "--features", "raytracing", "--scene", "cumulus",
            "--set", "raytracing.spp=1", "--set", "raytracing.cloudMarch=2",
            "--set", "raytracing.accumulate=0", "--set", "raytracing.cloudWindStep=0",
            "--camera", camera or "0,2000,0,0,3000,-100,15", "--clouds", clouds, "--cirrus", "0",
            "--sun", sun, "--no-validation", "--frames", "1", "--width", str(width),
            "--height", str(height), "--output", str(image)]
    if segments or camera:
        args += ["--set", f"raytracing.cloudTime={17 + index * 9}"]
    if index >= len(CUMULUS):
        args.append("--clouds-maritime")
    with (folder / f"capture-{index}.log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    with image.open("rb") as f:
        if (f.readline().strip() != b"PF" or f.readline().split() != [str(width).encode(), str(height).encode()]
                or float(f.readline()) != -1.0):
            raise ValueError("Expected little endian RGB PFM")
        data = np.fromfile(f, dtype="<f4").reshape(height * width // 6, 18)
    # The first global camera jitter moves the footprint one sixth of a row.
    # Sample only within duplicated row pairs, accounting for the PFM y flip.
    if camera:
        pairs = data.reshape(height, -1, 18)[-2::-2].reshape(64, 96, 2, 32, 18)
        valid = pairs[..., 17] > 0.99
        if (valid.sum() < 500 or not np.isfinite(pairs).all() or pairs.min() < -1e-4
                or np.any(valid[..., 1:] & ~valid[..., :-1]) or pairs[..., 11].max() > 1.001
                or not np.allclose(pairs[..., 0, 13][valid[..., 0]], 1, atol=0.002)):
            raise ValueError("Invalid camera ray capture")
        np.savez_compressed(folder / f"camera-{index}.npz", rays=pairs.astype(np.float16))
        print(index, valid[..., 0].sum(), "rays", valid.sum(), "intervals", flush=True)
        return
    data = data.reshape(height, -1, 18)[::2].reshape(-1, 18)
    if segments:
        samples = data[data[:, 17] > 0.99]
        if (len(samples) < 500 or not np.isfinite(samples).all() or samples.min() < -1e-5
                or samples[:, 11].max() > 1.001 or samples[:, 4].max() > 2.71):
            raise ValueError("Invalid segment capture")
        (folder / "samples").mkdir(exist_ok=True)
        np.save(folder / "samples" / f"segment-{index}.npy", samples)
        print(index, len(samples), "segments", flush=True)
        return
    samples = data[data[:, 4] > 0]
    print(index, len(samples), samples[:, 17].min(), samples[:, 17].max(), samples[:, 14].mean(), flush=True)
    if not (len(samples) > 500 and np.isfinite(samples).all() and (samples >= 0).all()
            and samples[:, :17].max() <= 1.001 and samples[:, 17].min() > 1 and np.ptp(samples[:, 17]) < 0.02):
        raise ValueError("Invalid capture")
    np.save(sample_path(index), samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--segments", action="store_true", help="Capture random intervals")
    mode.add_argument("--camera", action="store_true", help="Capture paired phases along camera rays")
    args = parser.parse_args()
    cameras = [
        "-7500,1650,1050,-7450,1653,1140,43", "6500,800,880,6430,831,810,48",
        "-2390,2450,-1000,-2450,2436,-910,40", "1900,1820,-9800,1800,1810,-9830,58",
        "200,3670,0,200,3630,100,45", "-1600,1300,8400,-1690,1311,8300,36",
        "5100,1810,2200,5000,1820,2230,39",  # held out
        "-8030,1850,2400,-8010,1860,2300,47", "20,2710,100,110,2684,80,39",
        "-5120,410,30,-5060,434,120,42", "-2470,1850,-3000,-2550,1865,-2900,53",
        "1210,970,1900,1300,982,2000,46",  # held out
    ]
    shaders = prepare(args.segments, args.camera)
    for i in range(len(CONFIGS)):
        export(i, shaders, args.segments, cameras[i] if args.camera else None)
