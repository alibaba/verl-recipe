# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the frozen PPU vLLM 0.27 reload API inside its worker extension."""

import os
from contextlib import contextmanager
from importlib import metadata
from threading import RLock
from unittest.mock import patch

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

_RELOAD_LOCK = RLock()
_VERSION = "0.27.0+v0.1.0.ppu2.2.0"


@contextmanager
def reload_api():
    from vllm.model_executor.model_loader import reload

    if os.environ.get("RECOVERABLE_RL_DEVICE") != "ppu" or metadata.version("vllm") != _VERSION:
        raise RuntimeError("The PPU worker reload adapter requires the qualified vendor vLLM build")
    with _RELOAD_LOCK:
        if hasattr(reload, "start_reload") and hasattr(reload, "finish_reload"):
            yield False
            return
        if hasattr(reload, "start_reload") or hasattr(reload, "finish_reload"):
            raise RuntimeError("Mixed vLLM reload API; refusing a partial compatibility adapter")

        def finish(model, model_config, device):
            # The 0.27 API restores the device recorded by initialize_model,
            # and performs deferred post-load processing itself.
            reload.finalize_layerwise_reload(model, model_config)

        with (
            patch.object(reload, "start_reload", reload.initialize_layerwise_reload, create=True),
            patch.object(reload, "finish_reload", finish, create=True),
        ):
            yield True


class PpuWorkerExtension(vLLMColocateWorkerExtension):
    def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
        if peft_config or getattr(self.model_runner.vllm_config, "quant_config", None) is not None:
            raise ValueError("The PPU reload adapter currently accepts full BF16 weights only")
        with reload_api() as legacy:
            self._recoverable_legacy_reload = legacy
            try:
                return super().update_weights_from_ipc(peft_config, base_sync_done, use_shm)
            finally:
                self._recoverable_legacy_reload = False

    def _update_weights(self, weights, peft_config, base_sync_done):
        if getattr(self, "_recoverable_legacy_reload", False):
            # Layerwise reload can defer a tensor until another bucket arrives.
            # Its tensor must outlive the receiver's reused IPC buffer.
            weights = [(name, tensor.clone()) for name, tensor in weights]
        return super()._update_weights(weights, peft_config, base_sync_done)
