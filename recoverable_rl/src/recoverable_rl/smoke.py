# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check real upstream extension contracts without starting Ray or a model."""

from omegaconf import OmegaConf
from verl.workers.config import RolloutConfig

from .rollout import RecoverableHttpServer, RecoverableReplica, RecoverableServerAdapter


def check_rollout_contracts():
    config = RolloutConfig(name="recoverable_rl", custom={"recoverable_rl": {}})
    replica = RecoverableReplica.__new__(RecoverableReplica)
    replica.config = config
    replica.model_config = OmegaConf.create({"path": "/verified/model-cache"})
    OmegaConf.set_struct(replica.model_config, True)
    adapter = RecoverableServerAdapter.__new__(RecoverableServerAdapter)
    adapter.config = config
    prefix = replica._get_server_name_prefix()
    if prefix != adapter._get_server_name_prefix():
        raise RuntimeError("Rollout replica and weight adapter use different Ray server names")
    # The real native replica receives a strict DictConfig, not an already
    # resolved HFModelConfig. Do not require its optional local_path field.
    replica._get_server_env_vars([])
    server = RecoverableHttpServer.__new__(RecoverableHttpServer)
    return {
        "server_prefix": prefix,
        "structured_model_config": True,
        "worker_extension": server._get_worker_extension_cls(),
    }


if __name__ == "__main__":
    print(check_rollout_contracts())
