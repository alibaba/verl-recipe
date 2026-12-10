# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU protocol tests with fake engine actors; these do not certify NVIDIA recovery."""

import sys
from types import SimpleNamespace

import pytest

from recoverable_rl.config import RecoverableRLConfig
from recoverable_rl.recovery import RecoveryRequired, RolloutSupervisor


def remote(function):
    return SimpleNamespace(remote=function)


def settings(tmp_path):
    return RecoverableRLConfig(run_id="run", state_dir=str(tmp_path), harbor_url="http://harbor", agent_name="agent")


async def test_one_transport_timeout_is_suspected_not_a_destructive_rebuild(tmp_path):
    async def health():
        raise TimeoutError("transport uncertainty")

    async def idle():
        return None

    replica = SimpleNamespace(
        replica_rank=0, workers=[], servers=[SimpleNamespace(recoverable_rl_health=remote(health))]
    )
    trainer = SimpleNamespace(
        standalone_server_manager=SimpleNamespace(rollout_replicas=[replica]),
        standalone_checkpoint_manager=SimpleNamespace(wait_for_weight_update=idle),
    )
    supervisor = RolloutSupervisor(trainer, settings(tmp_path))
    await supervisor.poll()
    await supervisor.poll()
    assert supervisor.restarts == {}
    with pytest.raises(RecoveryRequired, match="confirmation"):
        await supervisor.poll()


@pytest.mark.parametrize("probe_version", [4, 5])
async def test_rejoin_requires_committed_weights_and_real_generation_probe(tmp_path, monkeypatch, probe_version):
    trace = []

    async def remove(addresses):
        trace.append("remove_old_route")

    async def add(addresses):
        trace.append("publish_new_route")

    async def probe(**kwargs):
        trace.append("generation_probe")
        return SimpleNamespace(token_ids=[1], extra_fields={"global_steps": probe_version})

    class Replica:
        def __init__(self, rank, config, model, gpus):
            self.replica_rank = rank
            self.servers = [SimpleNamespace(generate=remote(probe))]

        async def init_standalone(self, resource_pool):
            trace.append("rebuild_processes")

        def get_request_server_endpoints(self):
            return [("new", self.servers[0])]

    class Weights:
        def __init__(self, config=None, actor_wg=None, replicas=None):
            self.config, self.actor_wg = config, actor_wg
            self.applied_version = 4
            self.membership_generation = "new-generation"

        def close(self):
            trace.append("close_old_generation")

        async def update_weights(self, version):
            assert version == 4
            trace.append("weights_committed")

    old = SimpleNamespace(
        replica_rank=0,
        servers=[object()],
        workers=[object()],
        config=object(),
        model_config=object(),
        gpus_per_node=1,
        resource_pool=object(),
        get_request_server_endpoints=lambda: [("old", object())],
    )
    manager = SimpleNamespace(
        rollout_replicas=[old],
        global_load_balancer=SimpleNamespace(remove_servers=remote(remove), add_servers=remote(add)),
    )
    manager.get_replicas = lambda: manager.rollout_replicas
    trainer = SimpleNamespace(
        standalone_server_manager=manager,
        standalone_checkpoint_manager=Weights(),
        tokenizer=SimpleNamespace(bos_token_id=1),
    )
    monkeypatch.setitem(sys.modules, "recoverable_rl.rollout", SimpleNamespace(RecoverableReplica=Replica))
    monkeypatch.setattr("recoverable_rl.recovery.ray.kill", lambda *args, **kwargs: trace.append("kill_old_actor"))
    monkeypatch.setattr("recoverable_rl.recovery.ray.nodes", lambda: [])
    supervisor = RolloutSupervisor(trainer, settings(tmp_path))
    if probe_version != 4:
        with pytest.raises(RecoveryRequired):
            await supervisor.rebuild(0, old)
        assert "publish_new_route" not in trace
    else:
        await supervisor.rebuild(0, old)
        assert trace.index("remove_old_route") < trace.index("rebuild_processes")
        assert trace.index("weights_committed") < trace.index("generation_probe") < trace.index("publish_new_route")
        assert manager.server_addresses == ["new"]
