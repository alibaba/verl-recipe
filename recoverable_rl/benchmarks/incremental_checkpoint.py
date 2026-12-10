# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU encoding/write benchmark. This is not a GPU training throughput benchmark."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch

from recoverable_rl.snapshot_store import ChunkReader, ChunkWriter, SnapshotStore
from recoverable_rl.state import sync_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--elements", type=int, default=1024 * 1024)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--changed-fraction", type=float, default=0.001)
    parser.add_argument("--optimizer-mode", choices=("dense", "sparse"), default="dense")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.elements <= 0 or args.steps <= 0 or not 0 <= args.changed_fraction <= 1:
        parser.error("Require positive sizes and changed-fraction in [0, 1]")
    torch.manual_seed(7)
    state = {
        "model": torch.randn(args.elements, dtype=torch.bfloat16),
        "optimizer_m": torch.randn(args.elements),
        "optimizer_v": torch.randn(args.elements),
    }
    results = []
    with tempfile.TemporaryDirectory(prefix="incremental-checkpoint-bench-") as directory:
        root = Path(directory)
        store = SnapshotStore(root / "objects")
        previous = None
        for step in range(args.steps):
            count = max(1, int(args.elements * args.changed_fraction)) if args.changed_fraction else 0
            if step:
                state["model"][:count].add_(0.125)
                count_optimizer = args.elements if args.optimizer_mode == "dense" else count
                state["optimizer_m"][:count_optimizer].mul_(0.99)
                state["optimizer_v"][:count_optimizer].add_(0.001)
            started = time.monotonic()
            native = root / "native.pt"
            with native.open("wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            sync_dir(root)
            native_seconds = time.monotonic() - started
            started = time.monotonic()
            with store.lock:
                writer = ChunkWriter(store, chunk_bytes=65536, previous=previous)
                torch.save(state, writer)
                descriptor = writer.finish(root / f"step-{step}.json")
            incremental_seconds = time.monotonic() - started
            reader = ChunkReader(store, descriptor)
            reader.verify()
            restored = torch.load(reader, weights_only=False)
            assert all(torch.equal(state[key], restored[key]) for key in state)
            results.append(
                {
                    "step": step,
                    "native_bytes": native.stat().st_size,
                    "native_seconds": native_seconds,
                    "incremental_seconds": incremental_seconds,
                    **descriptor["metrics"],
                    "restored_exactly": True,
                }
            )
            previous = descriptor
    result = {
        "scope": "cpu_torch_serialization_and_posix_io_not_training_or_device_staging",
        "optimizer_mode": args.optimizer_mode,
        "changed_fraction": args.changed_fraction,
        "elements": args.elements,
        "results": results,
    }
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
