# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import sys

from recoverable_rl.cli import supervise


def test_out_of_process_watchdog_can_stop_a_blocked_control_operation(tmp_path):
    state = tmp_path / "state"
    command = [
        sys.executable,
        "-c",
        (
            "import os,time; from recoverable_rl.control import ControlPhase; "
            f"os.environ['RECOVERABLE_RL_STATE_DIR']={str(state)!r}; "
            "ControlPhase('weight_sync').begin(); time.sleep(60)"
        ),
    ]
    assert supervise(command, tmp_path / "checkpoints", "run", 0, state_dir=state, control_timeout=0.2) == 79


def test_watchdog_does_not_time_out_business_waits(tmp_path):
    command = [sys.executable, "-c", "import time; time.sleep(0.3)"]
    assert (
        supervise(command, tmp_path / "checkpoints", "run", 0, state_dir=tmp_path / "state", control_timeout=0.1) == 0
    )
