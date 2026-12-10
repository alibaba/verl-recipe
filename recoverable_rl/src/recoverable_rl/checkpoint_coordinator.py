# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Commit asynchronous rank snapshots together with the driver's data and queue state."""

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verl.trainer.runtime_extension import RuntimeCapability, SafePoint, SafePointDecision

from .checkpoint import publish_checkpoint
from .config import recipe_config
from .control import ControlPhase
from .model_cache import file_sha256
from .recovery import RecoveryRequired
from .snapshot_store import FORMAT, SnapshotStore, descriptor_store, read_descriptor
from .state import ArtifactStore, sync_dir


def verify_rank_receipts(checkpoint, run_id, participants):
    checkpoint = Path(checkpoint)
    world_size = participants["actor_world_size"]
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("Invalid checkpoint participant count")
    step = int(checkpoint.name.removeprefix("global_step_"))
    expected = set()
    for rank in range(world_size):
        receipt = json.loads((checkpoint / "actor" / f".incremental-rank-{rank}.json").read_bytes())
        identity = {
            "run_id": run_id,
            "execution_id": participants["execution_id"],
            "step": step,
            "rank": rank,
            "world_size": world_size,
            "role": "actor",
        }
        if any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError("Checkpoint rank acknowledgement identity mismatch")
        names = {f"{kind}_world_size_{world_size}_rank_{rank}.pt" for kind in ("model", "optim", "extra_state")}
        entries = receipt.get("files", [])
        if len(entries) != 3 or {item["path"] for item in entries} != names:
            raise ValueError("Checkpoint rank is missing model, optimizer or extra state")
        for entry in entries:
            path = checkpoint / "actor" / entry["path"]
            if path.is_symlink() or file_sha256(path) != entry["sha256"]:
                raise ValueError("Corrupt checkpoint descriptor acknowledgement")
            descriptor = read_descriptor(path)
            if any(descriptor.get(key) != value for key, value in identity.items()):
                raise ValueError("Checkpoint descriptor identity mismatch")
            descriptor_store(checkpoint.parent, descriptor)
        expected.update(names)
    actual = {path.name for path in (checkpoint / "actor").glob("*_world_size_*_rank_*.pt")}
    if actual != expected:
        raise ValueError("Checkpoint participant set does not match its shards")


def wait_and_commit(root, step, run_id, execution_id, timeout):
    root = Path(root)
    checkpoint = root / f"global_step_{step}"
    config = json.loads((checkpoint / "actor/fsdp_config.json").read_bytes())
    world_size = config["world_size"]
    if config.get("FSDP_version") != 2 or type(world_size) is not int or world_size <= 0:
        raise ValueError("Incremental checkpoint requires a valid FSDP2 participant manifest")
    participants = {"actor_world_size": world_size, "execution_id": execution_id}
    started = time.monotonic()
    while True:
        for rank in range(world_size):
            error_path = checkpoint / "actor" / f".incremental-error-{rank}.json"
            if error_path.exists():
                raise RecoveryRequired("An asynchronous checkpoint rank failed; preserve the last committed snapshot")
        if all((checkpoint / "actor" / f".incremental-rank-{rank}.json").exists() for rank in range(world_size)):
            break
        if time.monotonic() - started >= timeout:
            raise RecoveryRequired("Checkpoint acknowledgements did not complete within the save deadline")
        time.sleep(min(0.05, timeout / 10))
    verify_rank_receipts(checkpoint, run_id, participants)
    # Tensor bytes were hashed and fsynced by their writers. The step manifest
    # hashes only descriptors and driver files, avoiding a second tensor read.
    return publish_checkpoint(root, step, run_id, participants=participants)


def retain_and_collect(root, run_id, keep):
    """Run on the driver at a safe point, after whole-snapshot publication."""
    root = Path(root)
    complete = []
    for path in root.glob("global_step_*/.recoverable_rl_complete.json"):
        manifest = json.loads(path.read_bytes())
        if manifest.get("run_id") == run_id:
            complete.append((manifest["step"], path.parent))
    if keep is not None:
        if type(keep) is not int or keep < 2:
            raise ValueError("Retain at least two committed checkpoints")
        for _, path in sorted(complete, reverse=True)[keep:]:
            shutil.rmtree(path)
        sync_dir(root)
    removed = 0
    for store_path in (root / ".recoverable_rl_objects").glob("*/world_*/rank_*"):
        store = SnapshotStore(store_path)
        with store.lock:
            # Include descriptors in *uncommitted* steps as well: a writer may
            # have completed one part of the next snapshot. Never collect it.
            references = []
            for path in root.glob("global_step_*/actor/*_world_size_*_rank_*.pt"):
                with path.open("rb") as stream:
                    if stream.read(1) != b"{":
                        continue
                descriptor = read_descriptor(path)
                if descriptor.get("format") == FORMAT and descriptor_store(root, descriptor).root == store_path:
                    references.append(path)
            removed += store.collect(references)
    return removed


class IncrementalCheckpointCallback:
    name = "recoverable_rl.checkpoints"
    api_version = 1
    required_capabilities = (RuntimeCapability.SAFE_POINTS,)

    def __init__(self, config):
        self.config = config
        self.settings = recipe_config(config)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-commit")
        self.pending = None
        self.closed = False
        self.phase = None

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        self.flush()
        root = Path(checkpoint_dir).parent
        execution_id = self.settings.execution_id or os.getenv("RECOVERABLE_RL_ATTEMPT_ID", "unsupervised")
        self.root = root
        self.phase = ControlPhase("checkpoint") if os.getenv("RECOVERABLE_RL_STATE_DIR") else None
        if self.phase:
            self.phase.begin()
        self.pending = self.executor.submit(
            wait_and_commit,
            root,
            global_step,
            self.settings.run_id,
            execution_id,
            self.settings.incremental_checkpoint.save_timeout,
        )
        if not async_save:
            self.flush()

    def flush(self, *, completed_only=False):
        if self.pending is None or (completed_only and not self.pending.done()):
            return
        try:
            manifest = self.pending.result(timeout=self.settings.incremental_checkpoint.save_timeout + 1)
        except BaseException as error:
            if self.phase:
                self.phase.end(success=False)
            raise RecoveryRequired("Asynchronous checkpoint was not committed") from error
        self.pending = None
        if self.phase:
            self.phase.end()
        ArtifactStore(self.settings.state_dir).event("checkpoint", "COMMITTED", step=manifest["step"])
        retain_and_collect(self.root, self.settings.run_id, self.config.trainer.max_actor_ckpt_to_keep)

    def on_event(self, context, event):
        pass

    def on_safe_point(self, context, safe_point):
        self.flush(completed_only=safe_point not in (SafePoint.AFTER_FIT, SafePoint.TERMINAL_FAILURE))
        return SafePointDecision.CONTINUE

    def close(self):
        if not self.closed:
            try:
                self.flush()
            finally:
                self.closed = True
                self.executor.shutdown(wait=False, cancel_futures=True)


def configure_checkpointing(config, settings):
    if not settings.incremental_checkpoint.enabled:
        return
    from omegaconf import open_dict
    from verl.trainer.ppo.utils import need_critic

    if need_critic(config):
        raise ValueError("Incremental checkpoints currently require actor-only GRPO")
    if config.trainer.save_freq <= 0:
        raise ValueError("Set a positive save_freq when enabling incremental checkpoints")
    if config.trainer.get("default_hdfs_dir") is not None:
        raise ValueError("Incremental checkpoints require a shared POSIX volume, without HDFS upload")
    callback = "recoverable_rl.checkpoint_coordinator.IncrementalCheckpointCallback"
    if config.trainer.get("checkpoint_callback_class") not in (
        None,
        "recoverable_rl.checkpoint.DurableCheckpointCallback",
        callback,
    ):
        raise ValueError("Incremental checkpoints cannot replace another configured save callback")

    manager = "recoverable_rl.checkpoint_io.IncrementalFSDPCheckpointManager"
    checkpoint = config.actor_rollout_ref.actor.checkpoint
    if checkpoint.get("manager_class") not in (None, manager):
        raise ValueError("Incremental checkpointing cannot replace another configured training manager")
    if set(checkpoint.save_contents) != {"model", "optimizer", "extra"}:
        raise ValueError("Incremental snapshots require model, optimizer and extra without HF export")
    with open_dict(config):
        checkpoint.manager_class = manager
        checkpoint.manager_options = {
            **settings.incremental_checkpoint.model_dump(exclude={"enabled", "async_save"}),
            "run_id": settings.run_id,
            "execution_id": settings.execution_id,
        }
        checkpoint.async_save = settings.incremental_checkpoint.async_save
        config.trainer.checkpoint_callback_class = callback
