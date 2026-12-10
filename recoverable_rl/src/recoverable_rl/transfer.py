# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse upstream transports; publish success only after an acknowledged commit."""

import os
import time
from uuid import uuid4

from verl.checkpoint_engine import CheckpointEngineManager
from verl.utils.ray_utils import auto_await

from .control import ControlPhase
from .state import ArtifactStore


class RecoverableCheckpointManager(CheckpointEngineManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.membership_generation = uuid4().hex
        self.sync_sequence = 0
        self.applied_version = None
        self.failed = False
        self.journal = ArtifactStore(os.environ["RECOVERABLE_RL_STATE_DIR"])

    @auto_await
    async def update_weights(self, global_steps=None):
        if self.failed:
            raise RuntimeError("Failed communication generation must be fenced by job recovery")
        if type(global_steps) is not int or global_steps < 0:
            raise ValueError("Every recoverable RL weight update requires a real policy version")
        if self.applied_version is not None and global_steps < self.applied_version:
            raise ValueError("Cannot publish an older policy in the same membership generation")
        self.sync_sequence += 1
        sync_id = f"{self.membership_generation}:{self.sync_sequence}"
        started = time.monotonic()
        self.journal.event("weights", "STARTED", sync_id=sync_id, policy_version=global_steps)
        phase = ControlPhase("weight_sync")
        phase.begin()
        try:
            metrics = await super().update_weights(global_steps)
            # Includes commit for publish-capable engines; never label snapshot publication as installed weights.
            await self.wait_for_weight_update()
        except BaseException as error:
            phase.end(success=False)
            self.failed = True
            self.journal.event("weights", "FAILED", sync_id=sync_id, error_type=type(error).__name__)
            raise
        self.applied_version = global_steps
        self.journal.event(
            "weights", "COMMITTED", sync_id=sync_id, policy_version=global_steps, seconds=time.monotonic() - started
        )
        phase.end()
        return metrics
