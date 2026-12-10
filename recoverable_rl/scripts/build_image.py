# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build from clean committed archives; no Git credentials enter the image context."""

import argparse
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verl", required=True, type=Path)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--base-image", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--with-modelexpress", action="store_true")
    parser.add_argument("--device", choices=("nvidia", "ppu"), default="nvidia")
    args = parser.parse_args()
    if args.device == "ppu" and args.with_modelexpress:
        raise ValueError("ModelExpress has not been qualified for the vendor PPU runtime")
    if not re.fullmatch(r"[^\s]+@sha256:[a-f0-9]{64}", args.base_image):
        raise ValueError("Use an actual digest-pinned CUDA 13 verl base image")
    for root in (args.verl, args.recipe):
        if git(root, "status", "--porcelain"):
            raise ValueError(f"Commit or isolate changes before building: {root}")
    verl_sha, recipe_sha = git(args.verl, "rev-parse", "HEAD"), git(args.recipe, "rev-parse", "HEAD")
    required = (args.recipe / "recoverable_rl/REQUIRED_VERL.txt").read_text().strip()
    if required != verl_sha:
        raise ValueError("REQUIRED_VERL.txt does not match the actual core checkout")
    with tempfile.TemporaryDirectory(prefix="recoverable-rl-build-") as temporary:
        staging = Path(temporary)
        for name, root, path in (("verl-src", args.verl, None), ("recipe", args.recipe, "recoverable_rl")):
            archive = staging / f"{name}.tar"
            with archive.open("wb") as stream:
                subprocess.run(
                    ["git", "-C", str(root), "archive", "HEAD", *([path] if path else [])], stdout=stream, check=True
                )
            target = staging / name
            target.mkdir()
            with tarfile.open(archive) as tar:
                tar.extractall(target, filter="data")
        subprocess.run(
            [
                "docker",
                "buildx",
                "build",
                "--platform",
                "linux/amd64",
                "--file",
                str(staging / "recipe/recoverable_rl" / ("Dockerfile.ppu" if args.device == "ppu" else "Dockerfile")),
                "--build-arg",
                f"BASE_IMAGE={args.base_image}",
                "--build-arg",
                f"VERL_COMMIT={verl_sha}",
                "--build-arg",
                f"RECIPE_COMMIT={recipe_sha}",
                "--build-arg",
                f"WITH_MODELEXPRESS={int(args.with_modelexpress)}",
                "--tag",
                args.tag,
                "--push" if args.push else "--load",
                str(staging),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
