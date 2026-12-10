# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import threading
from contextlib import nullcontext

import pytest
import torch
from hydra import compose, initialize_config_module
from transformers import PretrainedConfig
from verl.trainer.config import CheckpointConfig
from verl.trainer.runtime_extension import SafePoint
from verl.utils.checkpoint.fsdp_checkpoint_manager import create_fsdp_checkpoint_manager

from recoverable_rl.checkpoint import activate_recovery_checkpoint, committed_checkpoint
from recoverable_rl.checkpoint_coordinator import (
    IncrementalCheckpointCallback,
    retain_and_collect,
    wait_and_commit,
)
from recoverable_rl.checkpoint_io import stage_state
from recoverable_rl.config import IncrementalCheckpointConfig
from recoverable_rl.recovery import RecoveryRequired
from recoverable_rl.state import atomic_json
from recoverable_rl.train import validate


@pytest.fixture
def fsdp_metadata(monkeypatch):
    # Exercise the real save/load orchestration and optimizer with CPU tensors.
    # GPU/FSDP collectives are not certified by this test.
    import verl.utils.checkpoint.fsdp_checkpoint_manager as module

    import recoverable_rl.checkpoint_io as extension

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(module, "get_fsdp_state_ctx", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(module, "fsdp_version", lambda _: 2)
    monkeypatch.setattr(extension, "fsdp_version", lambda _: 2)


def model_and_optimizer():
    model = torch.nn.Linear(32, 32)
    model.config = PretrainedConfig()
    model.can_generate = lambda: False
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    return model, optimizer, scheduler


def train_step(model, optimizer, scheduler, batch):
    optimizer.zero_grad()
    model(batch).square().mean().backward()
    optimizer.step()
    scheduler.step()


def manager_for(model, optimizer, scheduler, *, background=False, **options):
    return create_fsdp_checkpoint_manager(
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        checkpoint_config=CheckpointConfig(
            manager_class="recoverable_rl.checkpoint_io.IncrementalFSDPCheckpointManager",
            manager_options={"run_id": "run", "chunk_bytes": 65536, **options},
            async_save=background,
        ),
    )


def driver_files(root, step):
    checkpoint = root / f"global_step_{step}"
    torch.save({"position": step}, checkpoint / "data.pt")
    (checkpoint / "transfer_queue").mkdir(exist_ok=True)
    atomic_json(checkpoint / "transfer_queue/state.json", {"step": step, "inflight": ["task"]})


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_tree_equal(a, b)
    else:
        assert left == right


def test_real_adam_state_restore_produces_identical_next_update(tmp_path, fsdp_metadata):
    torch.manual_seed(123)
    model, optimizer, scheduler = model_and_optimizer()
    batch = torch.randn(4, 32)
    manager = manager_for(model, optimizer, scheduler)
    train_step(model, optimizer, scheduler, batch)
    manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
    driver_files(tmp_path, 1)
    wait_and_commit(tmp_path, 1, "run", "unsupervised", 1)
    expected_rng = torch.get_rng_state().clone()
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    train_step(model, optimizer, scheduler, batch)
    expected = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    restored_model, restored_optimizer, restored_scheduler = model_and_optimizer()
    restored_manager = manager_for(restored_model, restored_optimizer, restored_scheduler)
    restored_manager.load_checkpoint(str(committed_checkpoint(tmp_path, "run") / "actor"))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert_tree_equal(restored_optimizer.state_dict(), saved_optimizer)
    train_step(restored_model, restored_optimizer, restored_scheduler, batch)
    assert_tree_equal(restored_model.state_dict(), expected)
    assert_tree_equal(restored_optimizer.state_dict(), expected_optimizer)
    assert scheduler.state_dict() == restored_scheduler.state_dict()
    manager.close()
    restored_manager.close()


def test_async_save_isolates_tensors_before_next_update(tmp_path, fsdp_metadata, monkeypatch):
    import recoverable_rl.checkpoint_io as module

    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler, background=True)
    original = module.torch.save
    entered, release = threading.Event(), threading.Event()

    def slow_save(state, stream):
        entered.set()
        assert release.wait(5)
        return original(state, stream)

    monkeypatch.setattr(module.torch, "save", slow_save)
    expected = copy.deepcopy(model.state_dict())
    try:
        manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
        assert entered.wait(2)
        with torch.no_grad():
            model.weight.add_(10)
        assert not (tmp_path / "recoverable_rl_latest.json").exists()
    finally:
        release.set()
        manager.close()
    monkeypatch.setattr(module.torch, "save", original)
    driver_files(tmp_path, 1)
    wait_and_commit(tmp_path, 1, "run", "unsupervised", 1)
    manager.restore_root = tmp_path
    saved = manager._load_state_dict(tmp_path / "global_step_1/actor/model_world_size_1_rank_0.pt")
    assert_tree_equal(saved, expected)


def test_failed_async_write_preserves_previous_committed_step(tmp_path, fsdp_metadata, monkeypatch):
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler, background=True)
    manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
    manager.pending.result(timeout=5)
    driver_files(tmp_path, 1)
    wait_and_commit(tmp_path, 1, "run", "unsupervised", 1)

    def fail(*args, **kwargs):
        raise OSError("injected full disk")

    monkeypatch.setattr("recoverable_rl.snapshot_store.SnapshotStore.put", fail)
    manager.save_checkpoint(str(tmp_path / "global_step_2/actor"), global_step=2)
    with pytest.raises(OSError):
        manager.pending.result(timeout=5)
    driver_files(tmp_path, 2)
    with pytest.raises(RecoveryRequired, match="rank failed"):
        wait_and_commit(tmp_path, 2, "run", "unsupervised", 1)
    assert committed_checkpoint(tmp_path, "run").name == "global_step_1"
    with pytest.raises(OSError):
        manager.close()


def test_missing_rank_or_wrong_attempt_cannot_commit(tmp_path, fsdp_metadata):
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler)
    manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
    driver_files(tmp_path, 1)
    with pytest.raises(ValueError, match="identity"):
        wait_and_commit(tmp_path, 1, "run", "another-attempt", 1)
    config = tmp_path / "global_step_1/actor/fsdp_config.json"
    atomic_json(config, {"world_size": 2, "FSDP_version": 2})
    with pytest.raises(RecoveryRequired, match="deadline"):
        wait_and_commit(tmp_path, 1, "run", "unsupervised", 0.02)
    assert not (tmp_path / "recoverable_rl_latest.json").exists()
    manager.close()


def test_two_rank_commit_requires_both_shards_and_restore_checks_objects(tmp_path, fsdp_metadata, monkeypatch):
    from recoverable_rl.snapshot_store import descriptor_store, read_descriptor

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    managers = []
    for rank in range(2):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
        model, optimizer, scheduler = model_and_optimizer()
        manager = manager_for(model, optimizer, scheduler)
        managers.append(manager)
        manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
        if rank == 0:
            driver_files(tmp_path, 1)
            with pytest.raises(RecoveryRequired, match="deadline"):
                wait_and_commit(tmp_path, 1, "run", "unsupervised", 0.02)
    manifest = wait_and_commit(tmp_path, 1, "run", "unsupervised", 1)
    assert manifest["participants"]["actor_world_size"] == 2
    assert committed_checkpoint(tmp_path, "run").name == "global_step_1"
    descriptor = read_descriptor(tmp_path / "global_step_1/actor/model_world_size_2_rank_1.pt")
    descriptor_store(tmp_path, descriptor).path(descriptor["chunks"][0]).unlink()
    with pytest.raises(OSError):
        committed_checkpoint(tmp_path, "run")
    for manager in managers:
        manager.close()


def test_retention_gc_and_corrupt_latest_fallback(tmp_path, fsdp_metadata):
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler, full_every=2)
    for step in range(1, 5):
        with torch.no_grad():
            model.weight[0, 0].add_(1)
        manager.save_checkpoint(str(tmp_path / f"global_step_{step}/actor"), global_step=step)
        driver_files(tmp_path, step)
        wait_and_commit(tmp_path, step, "run", "unsupervised", 1)
        retain_and_collect(tmp_path, "run", 2)
        assert committed_checkpoint(tmp_path, "run").name == f"global_step_{step}"
    assert not (tmp_path / "global_step_1").exists()
    assert not (tmp_path / "global_step_2").exists()
    latest = tmp_path / "global_step_4/actor/model_world_size_1_rank_0.pt"
    latest.write_bytes(b"corrupt")
    assert committed_checkpoint(tmp_path, "run").name == "global_step_3"
    with pytest.raises(ValueError, match="corrupt"):
        committed_checkpoint(tmp_path, "run", fallback=False)
    manager.close()


def test_committed_snapshot_is_immutable(tmp_path, fsdp_metadata):
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler)
    manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
    driver_files(tmp_path, 1)
    wait_and_commit(tmp_path, 1, "run", "unsupervised", 1)
    with pytest.raises(ValueError, match="immutable"):
        manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
    manager.close()


def test_fallback_can_resume_and_save_the_failed_step_again(tmp_path, fsdp_metadata):
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler)
    for step in (1, 2):
        manager.save_checkpoint(str(tmp_path / f"global_step_{step}/actor"), global_step=step)
        driver_files(tmp_path, step)
        wait_and_commit(tmp_path, step, "run", "unsupervised", 1)
    (tmp_path / "global_step_2/actor/model_world_size_1_rank_0.pt").write_bytes(b"broken")
    selected = committed_checkpoint(tmp_path, "run")
    activate_recovery_checkpoint(tmp_path, selected, "run")
    assert selected.name == "global_step_1"
    assert list((tmp_path / ".quarantine").glob("global_step_2-*"))
    manager.save_checkpoint(str(tmp_path / "global_step_2/actor"), global_step=2)
    driver_files(tmp_path, 2)
    wait_and_commit(tmp_path, 2, "run", "unsupervised", 1)
    assert committed_checkpoint(tmp_path, "run").name == "global_step_2"
    manager.close()


def test_export_is_readable_by_unextended_torch_and_preserves_driver_state(tmp_path, fsdp_metadata):
    from recoverable_rl.checkpoint_tools import export_checkpoint

    root = tmp_path / "source"
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler)
    manager.save_checkpoint(str(root / "global_step_1/actor"), global_step=1)
    driver_files(root, 1)
    wait_and_commit(root, 1, "run", "unsupervised", 1)
    exported = export_checkpoint(root, "run", tmp_path / "export")
    state = torch.load(exported / "actor/model_world_size_1_rank_0.pt", weights_only=False)
    assert_tree_equal(state, model.state_dict())
    assert torch.load(exported / "data.pt", weights_only=False) == {"position": 1}
    assert (exported / "transfer_queue/state.json").exists()
    assert committed_checkpoint(exported.parent, "run") == exported
    with pytest.raises(ValueError, match="empty"):
        export_checkpoint(root, "run", exported.parent)
    manager.close()


def test_driver_completion_waits_for_ack_and_flushes_on_exit(tmp_path, fsdp_metadata, monkeypatch):
    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "trainer": {"max_actor_ckpt_to_keep": 2},
            "actor_rollout_ref": {
                "rollout": {
                    "custom": {
                        "recoverable_rl": {
                            "run_id": "run",
                            "state_dir": str(tmp_path / "state"),
                            "harbor_url": "http://harbor",
                            "agent_name": "agent",
                            "incremental_checkpoint": {"enabled": True, "save_timeout": 5},
                        }
                    }
                }
            },
        }
    )
    model, optimizer, scheduler = model_and_optimizer()
    manager = manager_for(model, optimizer, scheduler)
    manager.save_checkpoint(str(tmp_path / "global_step_1/actor"), global_step=1)
    driver_files(tmp_path, 1)
    import recoverable_rl.checkpoint_coordinator as module

    commit = module.wait_and_commit
    release = threading.Event()

    def delayed(*args):
        assert release.wait(5)
        return commit(*args)

    monkeypatch.setattr(module, "wait_and_commit", delayed)
    callback = IncrementalCheckpointCallback(config)
    callback.on_save(None, 1, str(tmp_path / "global_step_1"), async_save=True)
    assert not (tmp_path / "recoverable_rl_latest.json").exists()
    callback.on_safe_point(None, SafePoint.STEP_BOUNDARY)
    assert not (tmp_path / "recoverable_rl_latest.json").exists()
    release.set()
    callback.on_safe_point(None, SafePoint.AFTER_FIT)
    assert committed_checkpoint(tmp_path, "run").name == "global_step_1"
    callback.close()
    callback.close()
    manager.close()


def test_state_staging_preserves_aliases_and_metadata():
    from collections import OrderedDict

    original = torch.ones(4)
    state = OrderedDict(a=original, b=original)
    state._metadata = {"": {"version": 1}}
    staged = stage_state(state)
    original.add_(1)
    assert staged["a"] is staged["b"]
    assert torch.equal(staged["a"], torch.ones(4))
    assert staged._metadata == state._metadata


def test_config_enables_both_worker_io_and_driver_completion(monkeypatch, tmp_path):
    for key, value in {
        "RECOVERABLE_RL_RUN_ID": "run",
        "RECOVERABLE_RL_STATE_DIR": str(tmp_path / "state"),
        "RECOVERABLE_RL_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        "HARBOR_SERVER_URL": "http://harbor",
        "REMOTE_AGENT_NAME": "agent",
    }.items():
        monkeypatch.setenv(key, value)
    with initialize_config_module(config_module="recoverable_rl.configs", version_base=None):
        config = compose(
            config_name="nvidia",
            overrides=[
                "actor_rollout_ref.rollout.n=2",
                "trainer.save_freq=1",
                "actor_rollout_ref.rollout.custom.recoverable_rl.incremental_checkpoint.enabled=true",
            ],
        )
    settings = validate(config)
    assert settings.incremental_checkpoint.enabled
    assert config.actor_rollout_ref.actor.checkpoint.async_save
    assert config.actor_rollout_ref.actor.checkpoint.manager_class.endswith("IncrementalFSDPCheckpointManager")
    callback = IncrementalCheckpointCallback(config)
    callback.on_safe_point(None, SafePoint.AFTER_FIT)
    callback.close()


@pytest.mark.parametrize("values", [{"max_depth": 33}, {"chunk_bytes": 1}, {"save_timeout": float("inf")}])
def test_invalid_resource_and_chain_limits_are_rejected(values):
    with pytest.raises(ValueError):
        IncrementalCheckpointConfig(**values)
