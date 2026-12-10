# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protect vendor accelerator packages and check real imports without allocating a device."""

import argparse
import importlib
import json
import os
from importlib import metadata
from pathlib import Path

PROTECTED = {
    "torch",
    "torchvision",
    "torchaudio",
    "vllm",
    "sglang",
    "triton",
    "flash-attn",
    "flashinfer-python",
    "flashinfer-cubin",
    "sgl-kernel",
    "deep-ep",
    "deep-gemm",
    "mooncake",
    "numpy",
    "transformers",
    "tokenizers",
    "torch-memory-saver",
}
STATE = Path("/opt/recoverable-rl-vendor-stack.json")
CONSTRAINTS = Path("/opt/recoverable-rl-vendor-constraints.txt")


def stack():
    packages = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"].lower().replace("_", "-")
        if name in PROTECTED or name.startswith(("nvidia-", "cuda-")):
            packages[name] = dist.version
    for name in ("torch", "vllm", "numpy", "transformers"):
        if name not in packages:
            raise RuntimeError(f"Missing vendor package: {name}")
    if os.environ.get("PPU_SDK") != "/usr/local/PPU_SDK":
        raise RuntimeError("The vendor PPU SDK environment was lost")
    for path in ("/usr/local/PPU_SDK", "/usr/local/pccl/nccl_wrapper/lib"):
        if not Path(path).is_dir():
            raise RuntimeError(f"Missing vendor runtime: {path}")
    return packages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "smoke"))
    action = parser.parse_args().action
    actual = stack()
    if action == "snapshot":
        STATE.write_text(json.dumps(actual, sort_keys=True, indent=2) + "\n")
        CONSTRAINTS.write_text("".join(f"{name}=={version}\n" for name, version in sorted(actual.items())))
        return
    if json.loads(STATE.read_text()) != actual:
        raise RuntimeError("The vendor accelerator package set changed during installation")
    for module in (
        "torch",
        "vllm",
        "ray",
        "transfer_queue",
        "recoverable_rl.ppu_collective",
        "fla.ops.cp.context",
        "verl.checkpoint_engine.nccl_checkpoint_engine",
        "recoverable_rl.train",
        "recoverable_rl.rollout",
        "recoverable_rl.register",
    ):
        importlib.import_module(module)
    import verl
    from ray.util.collective import nccl_available

    from recoverable_rl.ppu_worker import reload_api
    from recoverable_rl.smoke import check_rollout_contracts

    if Path(verl.__file__).resolve() != Path("/workspace/verl/verl/__init__.py"):
        raise RuntimeError("Imported a stale verl from the vendor image")
    if not nccl_available():
        raise RuntimeError("The PPU checkpoint collective backend was not registered")
    print(check_rollout_contracts())
    with reload_api():
        from vllm.model_executor.model_loader.reload import finish_reload, start_reload

        if not callable(start_reload) or not callable(finish_reload):
            raise RuntimeError("The PPU reload API adapter is unavailable")
    print("Vendor ABI and runtime imports passed; PPU execution and collectives require hardware acceptance")


if __name__ == "__main__":
    main()
