# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-process CPU DTensor serialization probe; does not certify GPU/PPU FSDP kernels."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from recoverable_rl.checkpoint_io import stage_state
from recoverable_rl.snapshot_store import ChunkReader, ChunkWriter, SnapshotStore


def worker(rank, directory):
    root = Path(directory)
    dist.init_process_group("gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        tensor = distribute_tensor(torch.arange(128, dtype=torch.float32), mesh, [Shard(0)])
        state = {"model": tensor, "optimizer": {"moment": tensor.clone(), "step": torch.tensor(3)}}
        staged = stage_state(state)
        expected = tensor.to_local().clone()
        tensor.to_local().add_(1000)
        store = SnapshotStore(root / f"objects-{rank}")

        def save():
            with store.lock:
                writer = ChunkWriter(store, chunk_bytes=65536)
                torch.save(staged, writer)
                return writer.finish()

        with ThreadPoolExecutor(max_workers=1) as executor:
            descriptor = executor.submit(save).result(timeout=30)
        reader = ChunkReader(store, descriptor)
        reader.verify()
        restored = torch.load(reader, weights_only=False)
        assert torch.equal(restored["model"].to_local(), expected)
        assert torch.equal(restored["optimizer"]["moment"].to_local(), expected)
        assert torch.equal(restored["model"].full_tensor(), torch.arange(128, dtype=torch.float32))
        (root / f"rank-{rank}.json").write_text(
            json.dumps({"rank": rank, "passed": True, "local_elements": expected.numel()})
        )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="distributed-snapshot-probe-") as directory:
        mp.spawn(worker, args=(directory,), nprocs=2, join=True)
        result = {
            "scope": "two_rank_cpu_gloo_dtensor_staging_background_save_and_restore",
            "gpu_ppu_fsdp_training": "not_executed",
            "ranks": [json.loads((Path(directory) / f"rank-{rank}.json").read_text()) for rank in range(2)],
        }
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
