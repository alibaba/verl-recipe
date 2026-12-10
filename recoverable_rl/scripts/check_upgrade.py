# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay only the core patch series onto a chosen clean upstream revision."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verl", type=Path, required=True)
    parser.add_argument("--target-ref", required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    target_sha = run("git", "-C", str(args.verl), "rev-parse", args.target_ref)
    recipe = Path(__file__).resolve().parents[1]
    manifest = json.loads((recipe / "patches/manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="recoverable-rl-upgrade-") as directory:
        subprocess.run(["git", "clone", "--no-hardlinks", str(args.verl), directory], check=True)
        subprocess.run(["git", "checkout", "--detach", target_sha], cwd=directory, check=True)
        subprocess.run(
            ["git", "am", "--3way", *[str(recipe / "patches" / item["file"]) for item in manifest["patches"]]],
            cwd=directory,
            check=True,
        )
        changed = run("git", "diff", "--name-only", target_sha, "HEAD", cwd=directory).splitlines()
        unexpected = sorted(set(changed) - set(manifest["allowed_paths"]))
        if unexpected:
            raise ValueError(f"Unexpected upstream change surface: {unexpected}")
        subprocess.run(
            [
                args.python,
                "-m",
                "pytest",
                "-q",
                "tests/trainer/ppo/v1/test_runtime_extension_on_cpu.py",
                "tests/trainer/ppo/v1/test_checkpoint_manager_selection_on_cpu.py",
                "tests/utils/ckpt/test_fsdp_checkpoint_factory_on_cpu.py",
                "tests/checkpoint_engine/test_fsdp_lora_only_checkpoint_on_cpu.py",
                "tests/utils/ckpt/test_checkpoint_cleanup_on_cpu.py",
                "tests/trainer/ppo/v1/test_checkpoint_callback_on_cpu.py",
            ],
            cwd=directory,
            env={**__import__("os").environ, "PYTHONPATH": directory},
            check=True,
        )
        print(
            json.dumps(
                {
                    "status": "cpu_replay_passed",
                    "target": args.target_ref,
                    "changed_paths": changed,
                    "gpu_acs_acceptance": "not_executed",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
