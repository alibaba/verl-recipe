# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Versioned delegated repair contract. ACK implementations remain external to verl."""

import asyncio
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field


class ResourceIdentity(BaseModel):
    ray_node_id: str = Field(min_length=1)
    kubernetes_node_uid: str = Field(min_length=1)
    pod_uid: str = Field(min_length=1)
    accelerator_ids: list[str] = Field(min_length=1)
    incarnation: str = Field(min_length=1)


class InfraAdapter:
    """HTTP v1 contract for an explicitly selected platform adapter, not a native ACK API.

    inspect returns immutable resource identity. repairs accepts an authorized,
    idempotent operation and query reports pending/ready/failed with the same ID.
    Ready resources are reused only by a new job after application-level validation.
    """

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    async def repair(self, *, ray_node_id, operation_id, run_id, timeout):
        async with asyncio.timeout(timeout), httpx.AsyncClient(timeout=min(timeout, 30)) as client:
            response = await client.get(f"{self.url}/v1/resources/{quote(ray_node_id, safe='')}")
            response.raise_for_status()
            identity = ResourceIdentity.model_validate(response.json())
            if identity.ray_node_id != ray_node_id:
                raise ValueError("Infra resource identity mismatch")
            request = {
                "schema_version": 1,
                "operation_id": operation_id,
                "run_id": run_id,
                "action": "repair",
                "owner": "rollout",
                "resource": identity.model_dump(),
            }
            response = await client.post(
                f"{self.url}/v1/repairs", json=request, headers={"Idempotency-Key": operation_id}
            )
            response.raise_for_status()
            while True:
                response = await client.get(f"{self.url}/v1/repairs/{quote(operation_id, safe='')}")
                response.raise_for_status()
                result = response.json()
                if result.get("operation_id") != operation_id:
                    raise ValueError("Infra operation identity mismatch")
                if result.get("status") == "ready":
                    return result
                if result.get("status") == "failed":
                    raise RuntimeError("Infra repair failed")
                if result.get("status") not in ("pending", "running", "unknown"):
                    raise ValueError("Invalid Infra operation status")
                await asyncio.sleep(min(1.0, timeout))
