# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from hydra import compose, initialize_config_module
from omegaconf import open_dict

from recoverable_rl.train import validate


@pytest.mark.parametrize("config_name", ["nvidia", "ppu"])
def test_packaged_hydra_config_composes_against_real_upstream(monkeypatch, tmp_path, config_name):
    for key, value in {
        "RECOVERABLE_RL_RUN_ID": "run",
        "RECOVERABLE_RL_STATE_DIR": str(tmp_path / "state"),
        "RECOVERABLE_RL_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        "HARBOR_SERVER_URL": "http://harbor",
        "REMOTE_AGENT_NAME": "agent",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("RECOVERABLE_RL_SUPERVISED", raising=False)
    with initialize_config_module(config_module="recoverable_rl.configs", version_base=None):
        config = compose(config_name=config_name, overrides=["actor_rollout_ref.rollout.n=2"])
    settings = validate(config)
    assert settings.run_id == "run"
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == config.data.train_batch_size
    checkpoint = config.actor_rollout_ref.rollout.checkpoint_engine
    assert checkpoint.engine_kwargs.nccl.rebuild_group
    if config_name == "ppu":
        assert checkpoint.custom_backend_module == "recoverable_rl.ppu_collective"
    with open_dict(config):
        config.actor_rollout_ref.rollout.custom.recoverable_rl.rollout_recovery = True
        config.trainer.save_freq = 1
        checkpoint.engine_kwargs.nccl.rebuild_group = False
    with pytest.raises(ValueError, match="rebuilding the NCCL group"):
        validate(config)


def test_user_profile_can_inherit_runtime_without_nested_searchpath(monkeypatch, tmp_path):
    from pathlib import Path

    from hydra import initialize_config_dir
    from omegaconf import OmegaConf

    for key, value in {
        "RECOVERABLE_RL_RUN_ID": "profile-run",
        "RECOVERABLE_RL_STATE_DIR": str(tmp_path / "state"),
        "RECOVERABLE_RL_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        "HARBOR_SERVER_URL": "http://harbor",
        "REMOTE_AGENT_NAME": "agent",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("RECOVERABLE_RL_SUPERVISED", raising=False)
    example = Path(__file__).resolve().parents[1] / "configs/training_profile.yaml.example"
    profile = OmegaConf.load(example)
    for key, value in {
        "data.train_files": ["/datasets/train.parquet"],
        "data.val_files": ["/datasets/val.parquet"],
        "data.train_batch_size": 2,
        "actor_rollout_ref.model.path": "/models/model",
        "actor_rollout_ref.rollout.n": 2,
        "actor_rollout_ref.rollout.nnodes": 2,
        "actor_rollout_ref.rollout.n_gpus_per_node": 8,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 8,
        "actor_rollout_ref.rollout.prompt_length": 229376,
        "actor_rollout_ref.rollout.response_length": 32768,
        "actor_rollout_ref.rollout.custom.recoverable_rl.task_pools": {"task": "pool"},
        "trainer.nnodes": 2,
        "trainer.n_gpus_per_node": 8,
        "trainer.save_freq": 1,
        "trainer.total_training_steps": 3,
    }.items():
        OmegaConf.update(profile, key, value)
    OmegaConf.save(profile, tmp_path / "profile.yaml")
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        config = compose(config_name="profile")
    assert validate(config).run_id == "profile-run"
    assert config.actor_rollout_ref.rollout.prompt_length + config.actor_rollout_ref.rollout.response_length == 262144
