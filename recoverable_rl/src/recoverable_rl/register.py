# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load explicitly via VERL_USE_EXTERNAL_MODULES=recoverable_rl.register."""

from verl.workers.rollout.base import _ROLLOUT_REGISTRY
from verl.workers.rollout.replica import RolloutReplicaRegistry


def _replica():
    from recoverable_rl.rollout import RecoverableReplica

    return RecoverableReplica


RolloutReplicaRegistry.register("recoverable_rl", _replica)
_ROLLOUT_REGISTRY[("recoverable_rl", "async")] = "recoverable_rl.rollout.RecoverableServerAdapter"

# Keep vLLM import lazy. Agent registration uses the existing upstream registry.
from recoverable_rl.register_agent import RecoverableRemoteAgentLoop  # noqa: E402,F401
