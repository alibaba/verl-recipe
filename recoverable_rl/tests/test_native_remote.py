# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native AgentLoop + real HTTP transport with synthetic model/server fixtures, not an ACS test."""

import email.policy
import io
import json
import socket
import tarfile
from email.parser import BytesParser
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from omegaconf import OmegaConf, open_dict

from recoverable_rl.remote import AmbiguousRun, HarborClient, InvalidRun, RemoteExecutor
from recoverable_rl.remote_agent import RecoverableRemoteAgentLoop
from recoverable_rl.state import ArtifactStore


async def test_silent_run_socket_has_keepalive_and_lost_reply_is_never_reposted(tmp_path, monkeypatch):
    import asyncio

    submissions, options = [], []

    async def accept(reader, writer):
        headers = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":", 1)[1]) for line in headers.splitlines() if line.lower().startswith(b"content-length:")
        )
        await reader.readexactly(length)
        submissions.append(headers.splitlines()[0])
        writer.transport.abort()  # Accepted task, but no provable HTTP result.

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    original = socket.socket

    class ObservedSocket(original):
        def setsockopt(self, level, option, value, *args):
            result = super().setsockopt(level, option, value, *args)
            try:
                if self.getpeername()[1] == port:
                    options.append((level, option, value, self.getsockopt(level, option)))
            except OSError:
                pass
            return result

    monkeypatch.setattr(socket, "socket", ObservedSocket)
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text("[task]\n")
    executor = RemoteExecutor(ArtifactStore(tmp_path / "state"), HarborClient(f"http://127.0.0.1:{port}"))
    try:
        for _ in range(2):
            with pytest.raises(AmbiguousRun):
                await executor.execute("attempt", str(task), {})
        assert submissions == [b"POST /api/v1/runs HTTP/1.1"]
        assert any(
            (level, option, value) == (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) and actual
            for level, option, value, actual in options
        )
        if hasattr(socket, "TCP_KEEPIDLE"):
            assert (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60, 60) in options
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize("model_version", [0, 1])
@pytest.mark.parametrize("sandbox_mode", ["claim", "server"])
async def test_native_remote_records_all_real_calls_and_fences_future_reuse(
    tmp_path, monkeypatch, model_version, sandbox_mode
):
    monkeypatch.setenv("RECOVERABLE_RL_GATEWAY_HOST", "127.0.0.1")
    app = FastAPI()
    submissions, generations = [], []
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text("[task]\n")

    @app.post("/api/v1/runs")
    async def submit(request: Request):
        content = await request.body()
        message = BytesParser(policy=email.policy.default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\nMIME-Version: 1.0\r\n\r\n".encode() + content
        )
        parts = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        payload = json.loads(parts["metadata"])
        # These are required by the deployed Server's AgentRunRequest, even
        # though the task directory is also included in the multipart archive.
        assert payload["job_id"] == "run"
        assert payload["task_id"] == "task"
        with tarfile.open(fileobj=io.BytesIO(parts["task_archive"]), mode="r:gz") as tar:
            assert "task/task.toml" in tar.getnames()
        expected = {"sandboxset_prefix": "task-digest-pool"} if sandbox_mode == "claim" else {}
        assert payload["environment_kwargs"] == expected
        submissions.append(payload)
        async with httpx.AsyncClient() as client:
            for index in range(2):
                response = await client.post(
                    payload["agent"]["llm_proxy_url"] + "/chat/completions",
                    json={"model": "policy", "messages": [{"role": "user", "content": f"turn-{index}"}]},
                )
                response.raise_for_status()
        return {"run_id": "fixture-run", "status": "completed", "rewards": {"reward": 0}}

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return [11, 12]

        def decode(self, *args, **kwargs):
            return "model text"

    async def generate(**kwargs):
        generations.append(kwargs)
        return SimpleNamespace(
            token_ids=[13, 14],
            log_probs=[-0.1, -0.2],
            stop_reason="completed",
            extra_fields={"global_steps": model_version},
        )

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    import asyncio

    serving = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    loop = RecoverableRemoteAgentLoop.__new__(RecoverableRemoteAgentLoop)
    loop.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 100,
                    "response_length": 200,
                    "multi_turn": {"format": "hermes"},
                    "custom": {
                        "recoverable_rl": {
                            "run_id": "run",
                            "execution_id": "old",
                            "state_dir": str(tmp_path / "state"),
                            "harbor_url": f"http://127.0.0.1:{sock.getsockname()[1]}",
                            "agent_name": "fixture",
                            "sandbox_mode": sandbox_mode,
                            "task_pools": {"task": "task-digest-pool"},
                        }
                    },
                }
            }
        }
    )
    loop.rollout_config = loop.config.actor_rollout_ref.rollout
    loop.tokenizer, loop.server_manager = Tokenizer(), SimpleNamespace(generate=generate)
    kwargs = {
        "uid": "uid",
        "session_id": 0,
        "global_steps": 5,
        "extra_info": {"task_id": "task", "task_path": str(task)},
    }
    try:
        outputs = await loop.run({"temperature": 0.7}, **kwargs)
        assert len(outputs) == 2
        assert all(output.response_ids == [13, 14] and output.response_logprobs == [-0.1, -0.2] for output in outputs)
        assert all(output.response_mask == [1, 1] and output.reward_score == 0 for output in outputs)
        assert all(output.extra_fields["max_global_steps"] == model_version for output in outputs)
        with open_dict(loop.config):
            loop.rollout_config.custom.recoverable_rl.execution_id = "new"
            loop.rollout_config.custom.recoverable_rl.restore_policy_version = 0
        if model_version > 0:
            with pytest.raises(InvalidRun, match="newer"):
                await loop.run({"temperature": 0.7}, **kwargs)
        else:
            restored = await loop.run({"temperature": 0.7}, **kwargs)
            assert restored[0].extra_fields["max_global_steps"] == 0
        assert len(submissions) == 1
        assert len(generations) == 2
    finally:
        server.should_exit = True
        await serving
        sock.close()
