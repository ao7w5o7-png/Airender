#!/usr/bin/env python3
"""Prepare and verify every configured shader, optionally warming one local GPU batch.

    python tools/prepare_shaders.py --jobs 4
    python tools/prepare_shaders.py --prewarm all

The default writes a pack alongside the build shaders. For installation, pass
--output with a dedicated folder and copy that folder next to the executable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--build", type=Path, default=Path("build"), help="configured build directory")
    parser.add_argument("--output", type=Path, help="shader folder (use a dedicated folder for installation), default <build>/shaders")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--force", action="store_true", help="bypass cached shader bytecode")
    parser.add_argument("--prewarm", help="all, collected, graphics, compute, nrd, raytracing or a feature/file.cs.dxil or .lib.dxil")
    parser.add_argument("--recipes", type=Path, help="override the local recorded pipeline file for offline replay")
    parser.add_argument("--batches", type=int, help="separate driver jobs, default 8 for compute/all")
    parser.add_argument("--batch", type=int, help="run only this 1-based batch, e.g. --batch 3 --batches 8")
    parser.add_argument("--editor", type=Path, help="path to aireditor.exe for D3D12 preparation")
    args = parser.parse_args()
    multi = args.prewarm in ("compute", "all", "raytracing", "collected")
    batches = args.batches if args.batches is not None else (8 if args.prewarm in ("compute", "all") else 1)
    if not 1 <= batches <= 64 or (args.batch is not None and not 1 <= args.batch <= batches):
        parser.error("expected 1 <= batch <= batches <= 64")
    if (not multi and batches != 1) or (not args.prewarm and args.batch):
        parser.error("splitting needs a compute, all, collected or raytracing batch")
    if args.recipes and not args.prewarm:
        parser.error("--recipes needs a --prewarm mode")
    build = args.build.resolve()
    root = (args.output or build / "shaders").resolve()
    manifest = build / "shaders" / "manifest.json"
    editor = args.editor or build / "apps" / "aireditor" / "Release" / "aireditor.exe"
    tools = Path(__file__).resolve().parent
    try:
        if not manifest.is_file():
            parser.error(f"missing {manifest}, configure a build with DXC first")
        if args.prewarm and not editor.is_file():
            parser.error(f"missing {editor}, build aireditor or supply --editor")
        if root != manifest.parent and root.exists() and any(p.name != "shaders.airpack" for p in root.iterdir()):
            parser.error(f"use a dedicated output directory without loose overrides: {root}")
        if args.recipes and not args.recipes.is_file():
            parser.error(f"missing recipe file {args.recipes}")
        start = time.monotonic()
        command = [sys.executable, "-I", tools / "shader_cache.py", "--manifest", manifest,
                   "--jobs", str(args.jobs), "--json"]
        if args.force:
            command.append("--force")
        result = subprocess.run(command, stdout=subprocess.PIPE)
        report = json.loads(result.stdout)
        if report["log"]:
            print(report["log"], file=sys.stderr)
        if result.returncode or not report["success"]:
            return 1
        print(f"Shaders: {report['compiled']} compiled, {report['hits']} hits, {report['restored']} restored, "
              f"{len(report['changed'])} changed in {time.monotonic() - start:.3f} s", flush=True)
        if report.get("registryChanged"):
            print(f"Shader inventory updated, {len(report['removed'])} retired outputs", flush=True)
        # The packer verifies the directory and compares every decoded entry before replacement.
        subprocess.run([sys.executable, "-I", tools / "shader_pack.py", "--manifest", manifest,
                        "--output", root / "shaders.airpack"], check=True)
        if args.prewarm:
            override = ["--recipes", args.recipes.resolve()] if args.recipes else []
            for index in ([args.batch] if args.batch else range(1, batches + 1)):
                print(f"Preparing {args.prewarm} batch {index}/{batches}", flush=True)
                subprocess.run([editor.resolve(), "--shaders", root, "--prewarm-pipelines", args.prewarm,
                                "--warmup-batch", str(index), str(batches), *override],
                               stdout=sys.stdout, stderr=subprocess.STDOUT, check=True)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
        print(f"preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
