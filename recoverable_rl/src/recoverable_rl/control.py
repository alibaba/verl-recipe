# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Out-of-process watchdog evidence for control operations, never Agent business waits."""

import os
from pathlib import Path
from uuid import uuid4

from .state import atomic_json, digest


def control_directory(state_dir, owner):
    return Path(state_dir) / "control" / digest(owner)


class ControlPhase:
    def __init__(self, phase):
        self.path = (
            control_directory(
                os.environ["RECOVERABLE_RL_STATE_DIR"], os.environ.get("RECOVERABLE_RL_ATTEMPT_ID", "unsupervised")
            )
            / f"{phase}.json"
        )
        self.operation_id = uuid4().hex
        self.phase = phase

    def begin(self):
        atomic_json(self.path, {"operation_id": self.operation_id, "phase": self.phase, "status": "STARTED"})

    def end(self, success=True):
        atomic_json(
            self.path,
            {"operation_id": self.operation_id, "phase": self.phase, "status": "DONE" if success else "FAILED"},
        )
