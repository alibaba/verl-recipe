# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from importlib import metadata

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict

from recoverable_rl.config import ModelExpressConfig
from recoverable_rl.model_loading import (
    check_model_loading_dependencies,
    configure_model_loading,
    model_loading_env,
    rollout_model_loading_env,
)
from recoverable_rl.train import validate


@pytest.fixture
def config(monkeypatch, tmp_path):
    for key, value in {
        "RECOVERABLE_RL_RUN_ID": "model-loading",
        "RECOVERABLE_RL_STATE_DIR": str(tmp_path / "state"),
        "RECOVERABLE_RL_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        "HARBOR_SERVER_URL": "http://harbor",
        "REMOTE_AGENT_NAME": "agent",
    }.items():
        monkeypatch.setenv(key, value)
    with initialize_config_module(config_module="recoverable_rl.configs", version_base=None):
        return compose(config_name="nvidia", overrides=["actor_rollout_ref.rollout.n=2"])


def test_opt_in_keeps_the_nccl_publication_manager(config):
    rollout = config.actor_rollout_ref.rollout
    before = rollout.load_format
    settings = validate(config)
    configure_model_loading(settings, rollout)
    assert rollout.load_format == before
    assert model_loading_env(settings.modelexpress, environ={"MX_SERVER_ADDRESS": "other-job:8001"}) == {}
    rollout.custom.recoverable_rl.modelexpress.enabled = True
    configure_model_loading(validate(config), rollout)
    assert rollout.load_format == "modelexpress"
    assert rollout.checkpoint_engine.backend == "nccl"
    assert rollout.checkpoint_manager_class == "recoverable_rl.transfer.RecoverableCheckpointManager"


def test_rollout_uses_the_resolved_verified_local_snapshot(config):
    rollout = config.actor_rollout_ref.rollout
    rollout.custom.recoverable_rl.modelexpress.enabled = True
    env = rollout_model_loading_env(rollout, "/cache/verified-manifest-digest", environ={})
    assert env["MX_MODEL_URI"] == "/cache/verified-manifest-digest"
    assert env["MX_SERVER_ADDRESS"] == env["MODEL_EXPRESS_URL"] == env["MX_METADATA_BACKEND"] == ""
    assert env["MX_LOAD_STRATEGY_CHAIN"] == "INFERENCE"
    assert env["MX_ARTIFACT_TRANSFER"] == "0"
    assert env["MX_DISABLE_PATCHES"] == "1"
    rollout.custom.recoverable_rl.modelexpress.model_uri = "s3://models/immutable-revision"
    env = rollout_model_loading_env(rollout, "/metadata-only", environ={})
    assert env["MX_MODEL_URI"] == "s3://models/immutable-revision"


@pytest.mark.parametrize("key", ["MX_SERVER_ADDRESS", "MODEL_EXPRESS_URL", "MX_METADATA_BACKEND", "MX_LOAD_PLUGIN"])
def test_mutable_rollout_cannot_become_an_immutable_checkpoint_donor(key):
    with pytest.raises(ValueError, match="mutable RL peers"):
        model_loading_env(ModelExpressConfig(enabled=True), environ={key: "configured"})


@pytest.mark.parametrize("uri", ["oss://bucket/model", "relative/path", "https://host/model", "s3:///empty-bucket"])
def test_unsupported_streamer_source_is_rejected(uri):
    with pytest.raises(ValueError, match="absolute local path"):
        ModelExpressConfig(enabled=True, model_uri=uri)


def test_conflicting_loader_and_source_are_rejected(config):
    rollout = config.actor_rollout_ref.rollout
    rollout.load_format = "modelexpress"
    with pytest.raises(ValueError, match="explicitly"):
        validate(config)
    rollout.custom.recoverable_rl.modelexpress.enabled = True
    rollout.load_format = "runai_streamer"
    with pytest.raises(ValueError, match="conflicts"):
        validate(config)
    rollout.load_format = "modelexpress"
    with open_dict(config):
        rollout.engine_kwargs.vllm = {"load-format": "dummy"}
    with pytest.raises(ValueError, match="engine_kwargs"):
        validate(config)
    rollout.engine_kwargs.vllm = {}
    rollout.custom.recoverable_rl.model_manifest = "/state/manifest.json"
    rollout.custom.recoverable_rl.modelexpress.model_uri = "s3://different-checkpoint"
    with pytest.raises(ValueError, match="not both"):
        validate(config)


def test_optional_packages_are_required_at_the_exact_integration_version(monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr("recoverable_rl.model_loading.metadata.version", missing)
    with pytest.raises(RuntimeError, match="every Ray node"):
        check_model_loading_dependencies()
    versions = {"modelexpress": "0.8.0", "vllm": "0.34.0"}
    monkeypatch.setattr("recoverable_rl.model_loading.metadata.version", versions.__getitem__)
    assert check_model_loading_dependencies() == versions
    versions["modelexpress"] = "0.7.0"
    with pytest.raises(RuntimeError, match="Expected modelexpress"):
        check_model_loading_dependencies()
    versions.update(modelexpress="0.8.0", vllm="0.22.0")
    with pytest.raises(RuntimeError, match="vLLM >= 0.23"):
        check_model_loading_dependencies()


def test_ppu_cannot_accidentally_enable_the_nvidia_loader(config, monkeypatch):
    config.actor_rollout_ref.rollout.custom.recoverable_rl.modelexpress.enabled = True
    monkeypatch.setenv("RECOVERABLE_RL_DEVICE", "ppu")
    with pytest.raises(ValueError, match="qualified for PPU"):
        validate(config)


def test_training_entry_propagates_model_loading_to_the_ray_job(config, monkeypatch):
    import recoverable_rl.train as training

    for key in ("MX_SERVER_ADDRESS", "MODEL_EXPRESS_URL", "MX_METADATA_BACKEND", "MX_LOAD_PLUGIN"):
        monkeypatch.delenv(key, raising=False)
    config.actor_rollout_ref.rollout.custom.recoverable_rl.modelexpress.enabled = True
    config.actor_rollout_ref.rollout.custom.recoverable_rl.modelexpress.model_uri = "s3://models/revision"
    captured = []
    monkeypatch.setattr(training, "validate_config", lambda **kwargs: None)
    monkeypatch.setattr(training, "run_ppo", lambda config, **kwargs: captured.append(OmegaConf.to_container(config)))
    monkeypatch.setattr(training.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(training.ray, "shutdown", lambda: None)
    training.main.__wrapped__(config)
    assert captured[0]["actor_rollout_ref"]["rollout"]["load_format"] == "modelexpress"
    env = captured[0]["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    assert env["MX_MODEL_URI"] == "s3://models/revision"
    assert env["MX_LOAD_STRATEGY_CHAIN"] == "INFERENCE"
