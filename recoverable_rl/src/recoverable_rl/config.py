# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict recipe-only settings; do not extend upstream dataclasses with platform fields."""

import math
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelExpressConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    model_uri: str | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("model_uri")
    @classmethod
    def storage_uri(cls, value):
        if value is None:
            return value
        parsed = urlparse(value)
        if Path(value).is_absolute() or (parsed.scheme in {"s3", "gs", "az"} and parsed.netloc):
            return value
        raise ValueError("ModelExpress requires an absolute local path or s3://, gs://, az:// URI")


class IncrementalCheckpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    async_save: bool = True
    chunk_bytes: int = Field(default=4 * 1024 * 1024, ge=64 * 1024, le=64 * 1024 * 1024)
    max_depth: int = Field(default=8, ge=0, le=32)
    full_every: int = Field(default=16, ge=1)
    save_timeout: float = Field(default=600, gt=0, allow_inf_nan=False)


class RecoverableRLConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(min_length=1)
    execution_id: str | None = None
    restore_policy_version: int | None = Field(default=None, ge=0)
    state_dir: str
    model_manifest: str | None = None
    modelexpress: ModelExpressConfig = Field(default_factory=ModelExpressConfig)
    incremental_checkpoint: IncrementalCheckpointConfig = Field(default_factory=IncrementalCheckpointConfig)
    model_cache_root: str = "/var/cache/recoverable-rl/models"
    download_workers: int = Field(default=4, gt=0)
    harbor_url: str
    agent_name: str
    model_name: str = "openai/policy"
    agent_kwargs: dict = Field(default_factory=dict)
    environment_kwargs: dict = Field(default_factory=dict)
    sandbox_mode: Literal["claim", "server"] = "claim"
    task_pools: dict[str, str] = Field(default_factory=dict)
    reward_key: str = "reward"
    client_class: str | None = None
    infra_url: str | None = None
    transport_timeout: float | None = None
    rollout_recovery: bool = False
    probe_timeout: float = Field(default=30, gt=0)
    poll_interval: float = Field(default=5, gt=0)
    recovery_timeout: float = Field(default=600, gt=0)
    max_replica_restarts: int = Field(default=2, ge=0)
    failure_confirmations: int = Field(default=3, ge=2)

    @field_validator("state_dir", "model_cache_root")
    @classmethod
    def absolute_path(cls, value):
        if not Path(value).is_absolute():
            raise ValueError("Runtime storage paths must be absolute")
        return value

    @field_validator("transport_timeout", "probe_timeout", "poll_interval", "recovery_timeout")
    @classmethod
    def finite_timeout(cls, value):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("Timeouts must be finite and positive, or null for business HTTP wait")
        return value


def recipe_config(config) -> RecoverableRLConfig:
    from omegaconf import OmegaConf

    value = config.actor_rollout_ref.rollout.custom.recoverable_rl
    return RecoverableRLConfig.model_validate(OmegaConf.to_container(value, resolve=True))
