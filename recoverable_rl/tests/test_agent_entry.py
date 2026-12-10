# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Composition/registration checks against real verl; no GPU or Ray cluster required."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict

from recoverable_rl.agent_train import prepare_agent_run
from recoverable_rl.state import ArtifactStore


@pytest.fixture
def config(monkeypatch, tmp_path):
    for key, value in {
        "RECOVERABLE_RL_RUN_ID": "agent-run",
        "RECOVERABLE_RL_STATE_DIR": str(tmp_path / "state"),
        "HARBOR_SERVER_URL": "http://harbor",
        "REMOTE_AGENT_NAME": "agent",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("RECOVERABLE_RL_SUPERVISED", raising=False)
    # prepare_agent_run writes env used by subsequent imports; restore it at teardown.
    for key in ("VERL_USE_EXTERNAL_MODULES", "TQ_RAY_NAMESPACE", "RECOVERABLE_RL_ATTEMPT_ID"):
        monkeypatch.setenv(key, "")
    with initialize_config_module(config_module="recoverable_rl.configs", version_base=None):
        return compose(config_name="agent")


@pytest.mark.parametrize(
    "backend,trainer", [("sglang", "sync"), ("vllm", "sync"), ("megatron_sglang", "remote_megatron_sglang")]
)
def test_agent_entry_preserves_backend_and_propagates_registration(config, monkeypatch, backend, trainer):
    config.actor_rollout_ref.rollout.name = backend
    config.trainer.v1.trainer_mode = trainer
    with open_dict(config):
        OmegaConf.update(
            config, "ray_kwargs.ray_init.runtime_env.env_vars", {"VERL_USE_EXTERNAL_MODULES": "example.from_yaml"}
        )
    monkeypatch.setenv("VERL_USE_EXTERNAL_MODULES", "example.from_shell")
    prepare_agent_run(config)
    assert config.actor_rollout_ref.rollout.name == backend
    assert config.trainer.v1.trainer_mode == trainer
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    assert env.VERL_USE_EXTERNAL_MODULES.split(",") == [
        "example.from_yaml",
        "example.from_shell",
        "recoverable_rl.register_agent",
    ]
    assert "recoverable_rl.register" not in env.VERL_USE_EXTERNAL_MODULES.split(",")
    assert env.TQ_RAY_NAMESPACE == config.ray_kwargs.ray_init.namespace
    assert config.actor_rollout_ref.rollout.custom.recoverable_rl.execution_id == env.RECOVERABLE_RL_ATTEMPT_ID


@pytest.mark.parametrize(
    "field,value",
    [
        ("rollout_recovery", True),
        ("incremental_checkpoint", {"enabled": True}),
        ("modelexpress", {"enabled": True}),
        ("restore_policy_version", 0),
    ],
)
def test_agent_only_entry_rejects_unowned_recovery(config, field, value):
    with open_dict(config):
        config.actor_rollout_ref.rollout.custom.recoverable_rl[field] = value
    with pytest.raises(ValueError, match="recoverable_rl.train"):
        prepare_agent_run(config)


def test_agent_entry_respects_persistent_fence(config):
    from recoverable_rl.remote import AmbiguousRun

    settings = config.actor_rollout_ref.rollout.custom.recoverable_rl
    ArtifactStore(settings.state_dir).put("agent-run/ambiguous-remote", {"attempt_id": "unknown"})
    with pytest.raises(AmbiguousRun):
        prepare_agent_run(config)


def test_agent_only_restart_cannot_reuse_old_training_trajectories(config):
    prepare_agent_run(config)
    with pytest.raises(ValueError, match="already used"):
        prepare_agent_run(config)


def test_agent_registration_does_not_import_vllm_or_managed_rollout():
    code = """
import sys
import recoverable_rl.register_agent
from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
assert "recoverable_rl_remote_agent" in _agent_loop_registry
assert "recoverable_rl.rollout" not in sys.modules
assert not any(name == "vllm" or name.startswith("vllm.") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sdk_adapter_preserves_exact_task_path(tmp_path, monkeypatch):
    from dataclasses import dataclass

    module = importlib.import_module("recoverable_rl.dataset")

    @dataclass
    class Example:
        index: int = 0
        split: str = "train"

    class Adapter:
        def __init__(self, **kwargs):
            pass

        def to_row(self, example):
            return {"prompt": [{"role": "user", "content": "task"}], "extra_info": {}}

    monkeypatch.setattr(module, "_training_sdk", lambda: (None, None, Adapter))
    task = {"task_id": "one", "local_path": tmp_path / "one", "training_example": Example()}
    row = module.task_to_verl_row(task, 0, "train")
    assert row["extra_info"]["task_path"] == str((tmp_path / "one").resolve())
    assert row["extra_info"]["task_id"] == "one"


def test_live_python_and_shell_files_have_no_removed_recipe_dependency():
    root = Path(__file__).resolve().parents[2]
    assert not (root / "agentic").exists() and not (root / "remote_agent").exists()
    for directory in (root / "remote_megatron_sglang", root / "recoverable_rl/src"):
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".sh"}:
                text = path.read_text()
                assert "recipe.agentic" not in text and "recipe/agentic" not in text, path
                assert "from remote_agent" not in text and "import remote_agent" not in text, path
