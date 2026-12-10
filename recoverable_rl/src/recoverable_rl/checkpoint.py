# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish a complete training snapshot only after every participant has made it durable."""

import json
import os
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from .model_cache import file_sha256
from .state import atomic_json, sync_dir


def publish_checkpoint(root: Path, step: int, run_id: str, *, participants=None):
    checkpoint = root / f"global_step_{step}"
    pointer = root / "recoverable_rl_latest.json"
    if pointer.exists():
        previous = json.loads(pointer.read_bytes())
        if previous["run_id"] != run_id or previous["step"] > step:
            raise ValueError("Cannot overwrite another run or move the recovery pointer backwards")
    if (checkpoint / ".recoverable_rl_complete.json").exists():
        raise ValueError("A committed checkpoint is immutable")
    if not (checkpoint / "data.pt").is_file() or not (checkpoint / "actor").is_dir():
        raise ValueError("A complete actor and dataloader snapshot is required")
    if not (checkpoint / "transfer_queue").is_dir():
        raise ValueError("The separate_async TransferQueue snapshot is required")
    files = []
    for path in sorted(checkpoint.rglob("*")):
        if path.is_symlink():
            raise ValueError("Checkpoint cannot contain symlinks")
        if path.is_file() and path.name != ".recoverable_rl_complete.json":
            files.append(
                {"path": str(path.relative_to(checkpoint)), "size": path.stat().st_size, "sha256": file_sha256(path)}
            )
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    if not any(item["path"].startswith("actor/") for item in files):
        raise ValueError("Actor snapshot is empty")
    for directory, _, _ in os.walk(checkpoint, topdown=False):
        sync_dir(Path(directory))
    manifest = {"schema_version": 2 if participants else 1, "run_id": run_id, "step": step, "files": files}
    if participants:
        manifest["participants"] = participants
    atomic_json(checkpoint / ".recoverable_rl_complete.json", manifest)
    atomic_json(root / "recoverable_rl_latest.json", {"run_id": run_id, "step": step})
    return manifest


def _verify_checkpoint(checkpoint, run_id, step):
    manifest = json.loads((checkpoint / ".recoverable_rl_complete.json").read_bytes())
    if manifest.get("schema_version") not in (1, 2) or manifest.get("run_id") != run_id or manifest.get("step") != step:
        raise ValueError("Checkpoint manifest and pointer disagree")
    if not manifest.get("files"):
        raise ValueError("Empty checkpoint manifest")
    for item in manifest["files"]:
        path = checkpoint / item["path"]
        if not path.resolve().is_relative_to(checkpoint.resolve()) or path.is_symlink():
            raise ValueError("Unsafe checkpoint member")
        if path.stat().st_size != item["size"] or file_sha256(path) != item["sha256"]:
            raise ValueError("Incomplete or corrupt checkpoint")
    if manifest["schema_version"] == 2:
        from .checkpoint_coordinator import verify_rank_receipts
        from .snapshot_store import ChunkReader, descriptor_store, read_descriptor

        verify_rank_receipts(checkpoint, run_id, manifest["participants"])
        for path in (checkpoint / "actor").glob("*_world_size_*_rank_*.pt"):
            descriptor = read_descriptor(path)
            ChunkReader(descriptor_store(checkpoint.parent, descriptor), descriptor).verify()
    return checkpoint


def committed_checkpoint(root: Path, run_id: str, *, fallback=True) -> Path | None:
    pointer = root / "recoverable_rl_latest.json"
    if not pointer.exists():
        return None
    latest = json.loads(pointer.read_bytes())
    if latest["run_id"] != run_id or type(latest["step"]) is not int or latest["step"] < 0:
        raise ValueError("Checkpoint run identity or step mismatch")
    checkpoint = root / f"global_step_{latest['step']}"
    try:
        return _verify_checkpoint(checkpoint, run_id, latest["step"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        if fallback:
            candidates = []
            for path in root.glob("global_step_*"):
                suffix = path.name.removeprefix("global_step_")
                if suffix.isdecimal() and int(suffix) < latest["step"]:
                    candidates.append((int(suffix), path))
            for step, path in sorted(candidates, reverse=True):
                try:
                    return _verify_checkpoint(path, run_id, step)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        raise error


def activate_recovery_checkpoint(root: Path, checkpoint: Path, run_id: str):
    """Activate a verified fallback after the old execution has stopped.

    Call under the run's supervisor ownership. Quarantine forward checkpoints
    before rewinding latest, so the resumed step can be saved immutably again.
    """
    root, checkpoint = Path(root), Path(checkpoint)
    step = int(checkpoint.name.removeprefix("global_step_"))
    with FileLock(str(root / ".recovery.lock")):
        pointer = root / "recoverable_rl_latest.json"
        latest = json.loads(pointer.read_bytes())
        if latest["run_id"] != run_id or latest["step"] < step:
            raise ValueError("Recovery activation identity or step mismatch")
        if latest["step"] == step:
            return
        _verify_checkpoint(checkpoint, run_id, step)
        quarantine = root / ".quarantine"
        quarantine.mkdir(exist_ok=True)
        for path in root.glob("global_step_*"):
            suffix = path.name.removeprefix("global_step_")
            if suffix.isdecimal() and int(suffix) > step:
                os.rename(path, quarantine / f"{path.name}-{uuid4().hex}")
        sync_dir(quarantine)
        sync_dir(root)
        atomic_json(pointer, {"run_id": run_id, "step": step})


class DurableCheckpointCallback:
    def __init__(self, config):
        self.config = config

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        from .config import recipe_config

        if async_save:
            raise ValueError("Asynchronous saves need a completion callback before durable publication")
        settings = recipe_config(self.config)
        publish_checkpoint(Path(checkpoint_dir).parent, global_step, settings.run_id)
