# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in native vLLM ModelExpress storage loading, independent of policy refit."""

import os
from importlib import metadata
from pathlib import Path

from omegaconf import OmegaConf

from .config import ModelExpressConfig

MODELEXPRESS_VERSION = "0.8.0"
# A training replica's buffers change on every NCCL refit. They must not be
# advertised under ModelExpress's immutable initial-checkpoint identity.
_NO_METADATA = ("MX_SERVER_ADDRESS", "MODEL_EXPRESS_URL", "MX_METADATA_BACKEND", "MX_LOAD_PLUGIN")


def validate_model_loading(settings, rollout):
    options = settings.modelexpress
    if not options.enabled:
        if rollout.load_format in {"modelexpress", "mx"}:
            raise ValueError("Enable custom.recoverable_rl.modelexpress explicitly")
        return
    if os.environ.get("RECOVERABLE_RL_DEVICE") == "ppu":
        raise ValueError("ModelExpress loading has not been qualified for PPU")
    if rollout.load_format not in {"dummy", "auto", "modelexpress"}:
        raise ValueError("ModelExpress conflicts with the selected rollout.load_format")
    kwargs = rollout.engine_kwargs.get("vllm", {}) or {}
    if any(key.replace("-", "_") == "load_format" for key in kwargs):
        raise ValueError("Configure the ModelExpress loader through the recipe, not engine_kwargs")
    if settings.model_manifest and options.model_uri:
        raise ValueError("Use the verified manifest path or an explicit ModelExpress URI, not both")


def configure_model_loading(settings, rollout):
    validate_model_loading(settings, rollout)
    if settings.modelexpress.enabled:
        rollout.load_format = "modelexpress"


def model_loading_env(options: ModelExpressConfig, model_path=None, environ=None):
    if not options.enabled:
        return {}
    environ = os.environ if environ is None else environ
    forbidden = [name for name in _NO_METADATA if environ.get(name)]
    if forbidden:
        raise ValueError(f"ModelExpress storage loading cannot publish mutable RL peers; unset {forbidden}")
    uri = options.model_uri
    if uri is None and model_path and Path(model_path).is_absolute():
        uri = str(model_path)
    # Empty values also override a Ray node's inherited metadata/URI settings.
    return {
        **dict.fromkeys(_NO_METADATA, ""),
        "MX_MODEL_URI": uri or "",
        "MX_LOAD_STRATEGY_CHAIN": "INFERENCE",
        "MX_ARTIFACT_TRANSFER": "0",
        "MX_P2P_COLD_START": "0",
        "MX_DISABLE_PATCHES": "1",
        "MODEL_EXPRESS_NO_SHARED_STORAGE": "0",
        "MODEL_EXPRESS_LOG_LEVEL": options.log_level,
    }


def rollout_model_loading_env(rollout, model_path=None, environ=None):
    value = rollout.custom.get("recoverable_rl", {}).get("modelexpress", {})
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    return model_loading_env(ModelExpressConfig.model_validate(value), model_path, environ)


def check_model_loading_dependencies():
    try:
        version = metadata.version("modelexpress")
        vllm_version = metadata.version("vllm")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError("Build/install the optional ModelExpress image dependencies on every Ray node") from error
    if version != MODELEXPRESS_VERSION:
        raise RuntimeError(f"Expected modelexpress=={MODELEXPRESS_VERSION}, found {version}")
    parts = vllm_version.split(".")
    if tuple(int(part) for part in parts[:2]) < (0, 23):
        raise RuntimeError("Native ModelExpress loading requires vLLM >= 0.23")
    return {"modelexpress": version, "vllm": vllm_version}
