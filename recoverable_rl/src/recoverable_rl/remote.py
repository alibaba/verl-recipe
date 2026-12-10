# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor transport and crash reconciliation; infrastructure failures never become rewards."""

import asyncio
import json
import math
import socket
import tarfile
import tempfile
from pathlib import Path
from typing import Protocol

import httpx
from filelock import FileLock

from .state import ArtifactStore


class AmbiguousRun(RuntimeError):
    """The server may have accepted a request; resubmission is unsafe."""


class InvalidRun(RuntimeError):
    """No verified terminal result is available for training."""


def check_ambiguous_run(store, run_id):
    if store.get(f"{run_id}/ambiguous-remote") is not None:
        raise AmbiguousRun("An unresolved remote submission fences this run; reconcile it before resuming")


def flag_ambiguous_run(store, run_id, attempt_id):
    try:
        store.put(f"{run_id}/ambiguous-remote", {"attempt_id": attempt_id})
    except ValueError:
        # Another ambiguous attempt already fenced the same run; keep the first evidence.
        pass
    store.event("remote", "AMBIGUOUS", run_id=run_id, attempt_id=attempt_id)


class AgentClient(Protocol):
    async def submit(self, attempt_id: str, task_path: str, payload: dict) -> dict: ...

    async def query(self, attempt_id: str) -> dict | None: ...


class HarborClient:
    """Existing internal /api/v1/runs multipart API, without blind POST retries.

    Servers with durable query/idempotency can implement AgentClient in a recipe adapter.
    The legacy synchronous endpoint has no proven query-by-attempt contract.
    """

    def __init__(self, server_url: str, transport_timeout: float | None = None):
        self.server_url, self.transport_timeout = server_url.rstrip("/"), transport_timeout

    async def submit(self, attempt_id, task_path, payload):
        path = Path(task_path).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("task_path must be a task directory")
        with tempfile.TemporaryFile() as archive:

            def pack():
                with tarfile.open(fileobj=archive, mode="w:gz") as tar:
                    for item in [path, *sorted(path.rglob("*"))]:
                        if item.is_symlink() or not (item.is_dir() or item.is_file()):
                            raise ValueError("Task archives cannot contain links or special files")
                        tar.add(item, arcname=str(Path(path.name) / item.relative_to(path)), recursive=False)
                archive.seek(0)

            await asyncio.to_thread(pack)
            # A synchronous run can be silent for the entire agent/verifier
            # execution. Keep the TCP flow alive through cluster NAT without
            # imposing a task deadline or retrying a possibly accepted POST.
            socket_options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
            for name, seconds in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 20), ("TCP_KEEPCNT", 3)):
                if (option := getattr(socket, name, None)) is not None:
                    socket_options.append((socket.IPPROTO_TCP, option, seconds))
            transport = httpx.AsyncHTTPTransport(socket_options=socket_options)
            async with httpx.AsyncClient(timeout=self.transport_timeout, transport=transport) as client:
                try:
                    response = await client.post(
                        f"{self.server_url}/api/v1/runs",
                        headers={"Idempotency-Key": attempt_id},
                        data={"metadata": json.dumps({"task_path": str(path), **payload})},
                        files={"task_archive": ("task.tar.gz", archive, "application/gzip")},
                    )
                except httpx.TransportError as error:
                    raise AmbiguousRun("Harbor submission outcome is unknown; query before retry") from error
            # HTTP errors may occur after acceptance too. Do not infer that the task never started.
            if response.is_error:
                raise AmbiguousRun(f"Harbor returned HTTP {response.status_code}; reconcile the attempt")
            return response.json()

    async def query(self, attempt_id):
        raise AmbiguousRun("This Harbor API cannot prove query-by-attempt; no transparent resubmission")


def verified_reward(result, reward_key="reward"):
    if result.get("status") != "completed" or result.get("error") or result.get("error_message"):
        raise InvalidRun("Agent infrastructure/execution error or incomplete result")
    value = (result.get("rewards") or {}).get(reward_key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidRun("Missing or non-finite verifier reward")
    if not result.get("run_id"):
        raise InvalidRun("Missing server run identity")
    return float(value)


class RemoteExecutor:
    def __init__(self, store: ArtifactStore, client: AgentClient, execution_id=None):
        self.store, self.client = store, client
        self.execution_id = execution_id

    async def execute(self, attempt_id, task_path, payload):
        # POSIX PV lock: no expiring lease that lets a second owner duplicate a live task.
        lock = FileLock(str(self.store.path(f"{attempt_id}/owner")) + ".lock", thread_local=False)
        lock.acquire(timeout=0)
        try:
            if (result := self.store.get(f"{attempt_id}/result")) is not None:
                return result
            if self.store.get(f"{attempt_id}/submitted") is not None:
                result = await self.client.query(attempt_id)
                if result is None:
                    raise AmbiguousRun("Attempt still running or unknown; do not start another Sandbox")
            else:
                self.store.put(f"{attempt_id}/submitted", {"attempt_id": attempt_id, "execution_id": self.execution_id})
                try:
                    result = await self.client.submit(attempt_id, task_path, payload)
                except AmbiguousRun:
                    result = await self.client.query(attempt_id)
                    if result is None:
                        raise
            if result.get("status") not in ("completed", "failed", "error", "timeout", "cancelled"):
                result = await self.client.query(attempt_id)
                if result is None or result.get("status") not in (
                    "completed",
                    "failed",
                    "error",
                    "timeout",
                    "cancelled",
                ):
                    raise AmbiguousRun("The task has not reached a known terminal state")
            # Preserve the original result even when invalid; never manufacture reward=0.
            self.store.put(f"{attempt_id}/result", result)
            return result
        finally:
            lock.release()
