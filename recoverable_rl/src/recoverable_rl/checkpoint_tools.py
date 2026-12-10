# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Materialize a committed incremental snapshot for native tools and model mergers."""

import hashlib
import os
import shutil
from pathlib import Path

from .checkpoint import committed_checkpoint, publish_checkpoint
from .snapshot_store import ChunkReader, descriptor_store, read_descriptor
from .state import sync_dir


def export_checkpoint(root, run_id, output_root):
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    checkpoint = committed_checkpoint(root, run_id)
    if checkpoint is None:
        raise ValueError("No committed checkpoint to export")
    if output_root == root or output_root.is_relative_to(root):
        raise ValueError("Export into a separate, empty checkpoint root")
    output_root.mkdir(parents=True, exist_ok=True)
    if any(output_root.iterdir()):
        raise ValueError("Checkpoint export destination must be empty")
    destination = output_root / checkpoint.name
    for source in sorted(checkpoint.rglob("*")):
        if source.is_symlink():
            raise ValueError("Cannot export checkpoint symlinks")
        if source.is_dir():
            (destination / source.relative_to(checkpoint)).mkdir(parents=True, exist_ok=True)
            continue
        if source.name == ".recoverable_rl_complete.json" or source.name.startswith(".incremental-"):
            continue
        target = destination / source.relative_to(checkpoint)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as stream:
            incremental = source.suffix == ".pt" and stream.read(1) == b"{"
        if incremental:
            descriptor = read_descriptor(source)
            reader = ChunkReader(descriptor_store(root, descriptor), descriptor)
            hasher = hashlib.sha256()
            with target.open("wb") as stream:
                while chunk := reader.read(descriptor["chunk_bytes"]):
                    hasher.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            if hasher.hexdigest() != descriptor["sha256"]:
                raise ValueError("Checkpoint export checksum mismatch")
        else:
            shutil.copyfile(source, target)
    step = int(checkpoint.name.removeprefix("global_step_"))
    publish_checkpoint(output_root, step, run_id)
    with (output_root / "latest_checkpointed_iteration.txt").open("w") as stream:
        stream.write(str(step))
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(output_root)
    return destination
