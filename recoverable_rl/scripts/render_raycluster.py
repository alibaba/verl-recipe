# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a KubeRay RayCluster from explicit capacity and storage inputs; never deploy it."""

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,50}$")
    namespace: str = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    image: str
    ray_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    service_account: str
    state_pvc: str
    dataset_pvc: str
    head_cpu: int = Field(gt=0)
    head_memory: str
    worker_replicas: int = Field(gt=0)
    worker_cpu: int = Field(gt=0)
    worker_memory: str
    worker_gpus: int = Field(gt=0)
    shared_memory: str

    @field_validator("image")
    @classmethod
    def pinned_image(cls, value):
        if not re.fullmatch(r"[^\s]+@sha256:[a-f0-9]{64}", value):
            raise ValueError("Use the built image's actual digest")
        return value


def render(profile: Profile):
    def pod(name, cpu, memory, gpus=0):
        resources = {"cpu": str(cpu), "memory": memory}
        if gpus:
            resources["nvidia.com/gpu"] = str(gpus)
        return {
            "spec": {
                "serviceAccountName": profile.service_account,
                "containers": [
                    {
                        "name": name,
                        "image": profile.image,
                        "env": [{"name": "POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}}],
                        "resources": {"requests": resources, "limits": dict(resources)},
                        "volumeMounts": [
                            {"name": "state", "mountPath": "/state"},
                            {"name": "dataset", "mountPath": "/datasets", "readOnly": True},
                            {"name": "models", "mountPath": "/var/cache/recoverable-rl/models"},
                            {"name": "shm", "mountPath": "/dev/shm"},
                        ],
                    }
                ],
                "volumes": [
                    {"name": "state", "persistentVolumeClaim": {"claimName": profile.state_pvc}},
                    {"name": "dataset", "persistentVolumeClaim": {"claimName": profile.dataset_pvc}},
                    {"name": "models", "emptyDir": {}},
                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": profile.shared_memory}},
                ],
            }
        }

    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayCluster",
        "metadata": {"name": profile.name, "namespace": profile.namespace},
        "spec": {
            "rayVersion": profile.ray_version,
            "headGroupSpec": {
                "rayStartParams": {"dashboard-host": "0.0.0.0", "num-gpus": "0"},
                "template": pod("ray-head", profile.head_cpu, profile.head_memory),
            },
            "workerGroupSpecs": [
                {
                    "groupName": "nvidia",
                    "replicas": profile.worker_replicas,
                    "minReplicas": profile.worker_replicas,
                    "maxReplicas": profile.worker_replicas,
                    "rayStartParams": {"num-gpus": str(profile.worker_gpus)},
                    "template": pod("ray-worker", profile.worker_cpu, profile.worker_memory, profile.worker_gpus),
                }
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(render(Profile.model_validate_json(args.profile.read_text())), indent=2) + "\n")


if __name__ == "__main__":
    main()
