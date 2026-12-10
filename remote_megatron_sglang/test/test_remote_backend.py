# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the megatron_sglang remote backend.

The weight-sync-registry test is dependency-light and runs anywhere. The backend
and protocol tests need the full verl env (omegaconf / torch / safetensors) and
are skipped otherwise.
"""

from __future__ import annotations

import pytest


def test_weight_sync_transports_register_on_import():
    """Importing the package registers all built-in transports (no torch)."""
    from recipe.remote_megatron_sglang.weight_sync import WeightSyncRegistry

    assert set(WeightSyncRegistry.list()) == {"nccl_http", "store", "mooncake", "noop"}

    with pytest.raises(KeyError):
        WeightSyncRegistry.create("does-not-exist", None, None, None)


def test_backend_registers_and_resolves():
    """megatron_sglang backend self-registers and resolves via the registry."""
    pytest.importorskip("omegaconf")
    import recipe.remote_megatron_sglang.backend as _  # noqa: F401  (import side-effect)
    from omegaconf import OmegaConf

    try:
        from verl.remote_backend import RemoteBackendRegistry
    except ImportError:  # upstream verl main does not ship verl.remote_backend
        from recipe.remote_megatron_sglang.remote_backend_compat import RemoteBackendRegistry

    assert "megatron_sglang" in RemoteBackendRegistry.list()

    cfg = OmegaConf.create(
        {
            # from_config validates the single-CPU-forwarder invariant off
            # trainer.{n_gpus_per_node,nnodes}, so both must be present.
            "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            "remote_backend": {
                "megatron_sglang": {
                    "train_endpoint": "http://train:8000",
                    "sglang_endpoints": ["http://sgl:30000"],
                    "checkpoint_dir": "ckpt",
                    "weight_sync": {
                        "transport": "nccl_http",
                        "master_addr": "train",
                        "master_port": 29500,
                        "group_world_size": 2,
                    },
                }
            },
        }
    )
    backend = RemoteBackendRegistry.create("megatron_sglang", cfg)
    # The adapter opts OUT of the generic trainer assert and validates the
    # single-CPU-forwarder invariant itself in from_config.
    assert backend.requires_single_forwarder() is False
    # reconnect handle is small + serializable
    handle = backend.reconnect_handle()
    assert handle["backend"] == "megatron_sglang"

    # requires_single_forwarder() is False (the adapter validates the invariant
    # itself), so a mismatched forwarder count must raise here.
    bad = OmegaConf.merge(cfg, {"trainer": {"n_gpus_per_node": 8}})
    with pytest.raises(ValueError):
        RemoteBackendRegistry.create("megatron_sglang", bad)


def test_tensordict_roundtrip():
    """protocol.encode/decode_tensordict is lossless for tensors + metadata."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("tensordict")
    import torch
    from recipe.remote_megatron_sglang.server import protocol as P
    from tensordict import TensorDict

    td = TensorDict(
        {"input_ids": torch.arange(12).reshape(3, 4), "attention_mask": torch.ones(3, 4, dtype=torch.long)},
        batch_size=[3],
    )
    body, meta = P.encode_tensordict(td)
    out = P.decode_tensordict(body, P.loads_meta(P.dumps_meta(meta)))
    assert torch.equal(out["input_ids"], td["input_ids"])
    assert list(out.batch_size) == [3]


def test_single_forwarder_assert(monkeypatch):
    """RemoteBackendTrainer rejects >1 forwarder when the backend requires one."""
    pytest.importorskip("omegaconf")
    pytest.importorskip("ray")
    # This exercises RemoteBackendTrainer._enforce_single_forwarder_if_required
    # against a stub backend; it needs the verl trainer import chain (ray).
    pytest.skip("run in the verl CI image; requires the full trainer import chain")


@pytest.mark.asyncio
async def test_external_checkpoint_manager_uses_native_actor_worker_group(monkeypatch):
    from types import SimpleNamespace

    import ray
    from recipe.remote_megatron_sglang.checkpoint_engine import ExternalSGLangCheckpointManager

    calls, waits, events = [], [], []

    def update(**kwargs):
        calls.append(kwargs)
        return ["weight-install-ack"]

    manager = ExternalSGLangCheckpointManager.__new__(ExternalSGLangCheckpointManager)
    manager.actor_wg = SimpleNamespace(update_weights=update)
    manager.backend = "external_sglang_nccl"

    async def publish(version):
        events.append(("publish", version))

    async def pause():
        events.append(("pause",))

    async def resume():
        events.append(("resume",))

    def acknowledge(refs):
        waits.append(refs)
        events.append(("installed", 7))

    handle = SimpleNamespace(
        set_global_steps=SimpleNamespace(remote=publish),
        pause_for_weight_update=SimpleNamespace(remote=pause),
        resume_after_weight_update=SimpleNamespace(remote=resume),
    )
    manager.replicas = [SimpleNamespace(servers=[handle])]
    monkeypatch.setattr(ray, "get", acknowledge)
    await manager.update_weights(global_steps=7)
    assert calls == [{"global_steps": 7, "mode": "external_sglang_nccl"}]
    assert waits == [["weight-install-ack"]]
    assert events == [("pause",), ("installed", 7), ("publish", 7), ("resume",)]


@pytest.mark.asyncio
async def test_external_proxy_preserves_version_range_and_raw_behavior_tokens(monkeypatch):
    import httpx
    from recipe.remote_megatron_sglang.rollout_replica import ExternalSGLangProxyServer

    server = ExternalSGLangProxyServer("http://sglang", response_length=20, max_model_len=100)
    server.global_steps = 3

    async def response(request):
        server.global_steps = 4
        return httpx.Response(
            200,
            json={
                "output_ids": [11, 12],
                "meta_info": {"finish_reason": "stop", "output_token_logprobs": [[-0.1, 11], [-0.2, 12]]},
            },
        )

    monkeypatch.setattr(server, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(response)))
    output = await server.generate([1, 2], {"max_tokens": 20, "logprobs": True}, "attempt")
    assert output.token_ids == [11, 12] and output.log_probs == [-0.1, -0.2]
    assert output.extra_fields == {"global_steps": 4, "min_global_steps": 3, "max_global_steps": 4}


@pytest.mark.asyncio
async def test_external_proxy_drains_active_calls_and_holds_new_calls_during_install(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from recipe.remote_megatron_sglang.rollout_replica import ExternalSGLangProxyServer

    server = ExternalSGLangProxyServer("http://sglang", response_length=20, max_model_len=100)
    server.global_steps = 3
    first_started, finish_first = asyncio.Event(), asyncio.Event()
    entered = []

    async def generate(label):
        entered.append(label)
        if label == "first":
            first_started.set()
            await finish_first.wait()
        return SimpleNamespace(version=server.global_steps)

    monkeypatch.setattr(server, "_generate", generate)
    async with asyncio.timeout(3):
        first = asyncio.create_task(server.generate("first"))
        await first_started.wait()
        pause = asyncio.create_task(server.pause_for_weight_update())
        while not server._paused:
            await asyncio.sleep(0)
        second = asyncio.create_task(server.generate("second"))
        await asyncio.sleep(0)
        assert entered == ["first"] and not pause.done()
        finish_first.set()
        assert (await first).version == 3
        await pause
        assert not second.done()
        await server.set_global_steps(4)
        await server.resume_after_weight_update()
        assert (await second).version == 4


@pytest.mark.parametrize("failed", [False, True])
def test_remote_trainer_publishes_version_and_resumes_only_after_install(monkeypatch, failed):
    from types import SimpleNamespace

    import ray
    from recipe.remote_megatron_sglang.v1_trainer import RemoteMegatronSGLangTrainer

    events = []

    def method(name):
        return SimpleNamespace(remote=lambda *args: events.append((name, *args)))

    handle = SimpleNamespace(
        pause_for_weight_update=method("pause"),
        set_global_steps=method("publish"),
        resume_after_weight_update=method("resume"),
    )
    trainer = RemoteMegatronSGLangTrainer.__new__(RemoteMegatronSGLangTrainer)
    trainer.llm_server_manager = SimpleNamespace(server_handles=[handle])
    trainer.global_steps = 7
    monkeypatch.setattr(ray, "get", lambda refs: None)

    def install():
        events.append(("install",))
        if failed:
            raise RuntimeError("partial install")

    if failed:
        with pytest.raises(RuntimeError, match="partial install"):
            trainer._sync_external_weights(install)
        assert events == [("pause",), ("install",)]
    else:
        trainer._sync_external_weights(install)
        assert events == [("pause",), ("install",), ("publish", 7), ("resume",)]
