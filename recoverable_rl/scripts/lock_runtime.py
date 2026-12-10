# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the small extension closure against the frozen NVIDIA core dependency graph."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verl", type=Path, required=True)
    parser.add_argument("--modelexpress", action="store_true", help="Lock the optional NVIDIA ModelExpress closure")
    args = parser.parse_args()
    recipe = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="recoverable-rl-lock-") as directory:
        constraints = Path(directory) / "core.txt"
        subprocess.run(
            [
                "uv",
                "export",
                "--project",
                str(args.verl),
                "--frozen",
                "--extra",
                "fsdp",
                "--extra",
                "vllm",
                "--no-dev",
                "--no-emit-project",
                "--no-hashes",
                "--quiet",
                "--output-file",
                str(constraints),
            ],
            check=True,
        )
        # Keep the already-frozen accelerator closure in uv.lock. ModelExpress
        # must not reinstall Torch/CUDA, including upstream's explicit overrides.
        core_packages = re.findall(r"(?m)^([A-Za-z][A-Za-z0-9_.-]*)", constraints.read_text())
        optional_args = []
        if args.modelexpress:
            optional_args = ["--override", str(constraints)]
            for name in core_packages:
                optional_args.extend(("--no-emit-package", name))
        subprocess.run(
            [
                "uv",
                "pip",
                "compile",
                str(recipe / "pyproject.toml"),
                "--extra",
                "oss",
                *(["--extra", "modelexpress"] if args.modelexpress else []),
                *optional_args,
                *(
                    [
                        "--extra-index-url",
                        "https://download.pytorch.org/whl/cu130",
                        "--index-strategy",
                        "unsafe-best-match",
                    ]
                    if args.modelexpress
                    else []
                ),
                "--python-platform",
                "x86_64-manylinux_2_28",
                "--python-version",
                "3.12",
                "--constraint",
                str(constraints),
                "--generate-hashes",
                "--no-header",
                "--no-annotate",
                "--quiet",
                "--output-file",
                str(recipe / ("modelexpress-requirements.txt" if args.modelexpress else "runtime-requirements.txt")),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
