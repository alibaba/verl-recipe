# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""FSDP2 state I/O extension; keep upstream capture, metadata and load semantics."""

import copy
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.fsdp_utils import fsdp_version

from .model_cache import file_sha256
from .snapshot_store import ChunkReader, ChunkWriter, SnapshotStore, descriptor_store, read_descriptor
from .state import atomic_json


def stage_state(state):
    """Detach and copy every tensor before returning control to the next optimizer step."""
    memo = {}

    def visit(value):
        if isinstance(value, torch.Tensor):
            if id(value) not in memo:
                memo[id(value)] = value.detach().to(device="cpu", copy=True)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(state)
    return copy.deepcopy(state, memo)


class IncrementalFSDPCheckpointManager(FSDPCheckpointManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if fsdp_version(self.model) != 2:
            raise ValueError("Incremental checkpointing currently requires FSDP2")
        if self.should_save_hf_model or self.should_save_lora_only:
            raise ValueError("Incremental training snapshots require native full-parameter state, without HF export")
        self.options = dict(self.checkpoint_config.manager_options)
        self.run_id = self.options["run_id"]
        self.execution_id = self.options.get("execution_id") or os.getenv("RECOVERABLE_RL_ATTEMPT_ID", "unsupervised")
        self.timeout = self.options.get("save_timeout", 600)
        self.background = bool(self.checkpoint_config.async_save)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-writer")
        self.pending = None
        self.previous = {}

    # Retention belongs to the driver after the *whole* snapshot is committed.
    def ensure_checkpoint_capacity(self, max_ckpt_to_keep):
        pass

    def register_checkpoint(self, new_path, max_ckpt_to_keep):
        pass

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        if hdfs_path is not None:
            raise ValueError("Incremental checkpoints require the configured shared POSIX volume")
        if self.pending is not None:
            self.pending.result(timeout=self.timeout)
        actor_path = Path(local_path)
        self.step_path, self.root = actor_path.parent, actor_path.parent.parent
        if (self.step_path / ".recoverable_rl_complete.json").exists():
            raise ValueError("A committed checkpoint is immutable; use a new run directory")
        self.step, self.role = global_step, actor_path.name
        self.store_ref = f".recoverable_rl_objects/{self.role}/world_{self.world_size}/rank_{self.rank}"
        if not (self.root / self.store_ref).resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Checkpoint object store cannot escape the run volume")
        self.store = SnapshotStore(self.root / self.store_ref)
        self.receipt_path = actor_path / f".incremental-rank-{self.rank}.json"
        self.error_path = actor_path / f".incremental-error-{self.rank}.json"
        self.receipt_path.unlink(missing_ok=True)
        self.error_path.unlink(missing_ok=True)
        self.parts = []
        # All distributed capture/barriers remain on the caller thread. Only immutable
        # CPU tensor serialization and filesystem work execute on the writer thread.
        super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)
        parts = list(self.parts)
        identity = self._identity()
        receipt_path, error_path = self.receipt_path, self.error_path

        def finish():
            try:
                entries = [future.result() for future in parts]
                atomic_json(receipt_path, {**identity, "files": entries})
            except BaseException as error:
                atomic_json(error_path, {**identity, "error_type": type(error).__name__})
                raise

        if self.background:
            self.pending = self.executor.submit(finish)
        else:
            finish()

    def _identity(self):
        return {
            "run_id": self.run_id,
            "execution_id": self.execution_id,
            "step": self.step,
            "rank": self.rank,
            "world_size": self.world_size,
            "role": self.role,
        }

    def _save_state_dict(self, state_dict, path):
        started = time.monotonic()
        snapshot = stage_state(state_dict)
        stage_seconds = time.monotonic() - started
        path = Path(path)
        identity = self._identity()
        store, store_ref = self.store, self.store_ref
        kind = path.name.split("_world_size_", 1)[0]
        options = dict(self.options)

        def write():
            began = time.monotonic()
            with store.lock:
                previous = self.previous.get(kind)
                full = identity["step"] % options.get("full_every", 16) == 0
                writer = ChunkWriter(
                    store,
                    chunk_bytes=options.get("chunk_bytes", 4 * 1024 * 1024),
                    previous=previous,
                    max_depth=options.get("max_depth", 8),
                    full=full,
                )
                torch.save(snapshot, writer)
                descriptor = writer.finish(
                    **identity,
                    store=store_ref,
                    kind=kind,
                    stage_seconds=stage_seconds,
                )
                descriptor["write_seconds"] = time.monotonic() - began
                atomic_json(path, descriptor)
                self.previous[kind] = descriptor
                return {
                    "path": path.name,
                    "sha256": file_sha256(path),
                    "metrics": descriptor["metrics"],
                    "stage_seconds": stage_seconds,
                    "write_seconds": descriptor["write_seconds"],
                }

        if self.background:
            future = self.executor.submit(write)
        else:
            future = Future()
            future.set_result(write())
        self.parts.append(future)

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        if del_local_after_load:
            raise ValueError("Incremental recovery cannot delete shared checkpoint descriptors")
        self.restore_root = Path(local_path).parent.parent
        super().load_checkpoint(local_path, hdfs_path, del_local_after_load)

    def _load_state_dict(self, path):
        with Path(path).open("rb") as stream:
            incremental = stream.read(1) == b"{"
        if not incremental:
            return super()._load_state_dict(path)
        descriptor = read_descriptor(path)
        if (
            descriptor["run_id"] != self.run_id
            or descriptor["world_size"] != self.world_size
            or descriptor["rank"] != self.rank
        ):
            raise ValueError("Checkpoint run or training topology mismatch")
        store = descriptor_store(self.restore_root, descriptor)
        reader = ChunkReader(store, descriptor)
        # Restore validates the whole stream; save avoids a second full-file pass.
        reader.verify()
        return torch.load(reader, weights_only=False)

    def close(self):
        completed = False
        try:
            if self.pending is not None:
                self.pending.result(timeout=self.timeout)
            completed = True
        finally:
            # A stuck filesystem operation cannot be interrupted by a Python
            # thread. Let the independent process watchdog enforce the deadline.
            self.executor.shutdown(wait=completed, cancel_futures=not completed)
