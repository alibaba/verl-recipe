# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import httpx
import pytest

from recoverable_rl.infra import InfraAdapter
from recoverable_rl.remote import AmbiguousRun, check_ambiguous_run, flag_ambiguous_run
from recoverable_rl.state import ArtifactStore


async def test_infra_identity_and_idempotent_operation_contract(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        if "/resources/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "ray_node_id": "ray-node",
                    "kubernetes_node_uid": "node-uid",
                    "pod_uid": "pod-uid",
                    "accelerator_ids": ["GPU-uuid"],
                    "incarnation": "incarnation",
                },
            )
        if request.method == "POST":
            assert request.headers["Idempotency-Key"] == "operation"
            assert json.loads(request.content)["resource"]["pod_uid"] == "pod-uid"
            return httpx.Response(200, json={"operation_id": "operation"})
        return httpx.Response(200, json={"operation_id": "operation", "status": "ready"})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        "recoverable_rl.infra.httpx.AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
    )
    result = await InfraAdapter("http://platform").repair(
        ray_node_id="ray-node", operation_id="operation", run_id="run", timeout=1
    )
    assert result["status"] == "ready"
    assert len(calls) == 3


def test_ambiguous_submission_fences_the_run_across_executions(tmp_path):
    flag_ambiguous_run(ArtifactStore(tmp_path), "run", "attempt-1")
    flag_ambiguous_run(ArtifactStore(tmp_path), "run", "attempt-2")
    with pytest.raises(AmbiguousRun):
        check_ambiguous_run(ArtifactStore(tmp_path), "run")
    assert ArtifactStore(tmp_path).get("run/ambiguous-remote")["attempt_id"] == "attempt-1"


def test_old_release_cannot_decrement_a_replacement_at_the_same_address():
    from verl.workers.rollout.router import GlobalRequestLoadBalancer

    address = "127.0.0.1:12345"
    router = GlobalRequestLoadBalancer({address: object()})
    old_id, _ = router.acquire_server("old-request")
    router.remove_servers([old_id])
    new_id = f"{address}#generation=new"
    router.add_servers({new_id: object()})
    acquired, _ = router.acquire_server("new-request")
    router.release_server(old_id)
    assert acquired == new_id
    assert router.get_inflight_count(new_id) == 1
    router.release_server(new_id)
    assert router.get_inflight_count(new_id) == 0
