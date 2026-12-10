# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small vLLM subclasses; preserve upstream engine launch and bucketed CUDA IPC."""

import logging
import os
import time

import ray
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica
from verl.workers.rollout.vllm_rollout.vllm_rollout import ServerAdapter

from .model_loading import rollout_model_loading_env

logger = logging.getLogger(__name__)


class RecoverableHttpServer(vLLMHttpServer):
    def _get_worker_extension_cls(self):
        if os.environ.get("RECOVERABLE_RL_DEVICE") == "ppu":
            return "recoverable_rl.ppu_worker.PpuWorkerExtension"
        return super()._get_worker_extension_cls()

    async def recoverable_rl_health(self):
        await self.engine.check_health()
        return {"global_steps": self.global_steps}


class RecoverableReplica(vLLMReplica):
    def _get_server_name_prefix(self):
        return "recoverable_rl_"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.nnodes != 1 or self.config.disaggregation.enabled:
            raise ValueError("Recoverable RL rollout currently requires single-node logical replicas without PD")
        if self.config.pipeline_model_parallel_size != 1 or self.config.data_parallel_size != 1:
            raise ValueError("Recoverable RL rollout currently supports TP with PP=DP=1")
        quantization = self.config.quantization
        if quantization and (quantization.linear or quantization.moe or quantization.config_file):
            raise ValueError("Quantized weight synchronization needs separate acceptance")
        self.server_class = ray.remote(RecoverableHttpServer)

    def _get_server_env_vars(self, node_ids):
        env = super()._get_server_env_vars(node_ids)
        path = getattr(self.model_config, "local_path", None) or self.model_config.path
        env.update(rollout_model_loading_env(self.config, path, {**os.environ, **env}))
        return env

    async def launch_servers(self):
        start = time.monotonic()
        await super().launch_servers()
        logger.info("rollout_started replica=%s seconds=%.3f", self.replica_rank, time.monotonic() - start)


class RecoverableServerAdapter(ServerAdapter):
    async def update_weights(self, *args, **kwargs):
        start = time.monotonic()
        result = await super().update_weights(*args, **kwargs)
        logger.info("rollout_refit replica=%s seconds=%.3f", self.replica_rank, time.monotonic() - start)
        return result
