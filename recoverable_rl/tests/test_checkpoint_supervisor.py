# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import sys

import pytest

from recoverable_rl.checkpoint import committed_checkpoint, publish_checkpoint
from recoverable_rl.cli import supervise


def snapshot(root, step=4):
    path = root / f"global_step_{step}"
    (path / "actor").mkdir(parents=True)
    (path / "actor/model.pt").write_bytes(b"model+optimizer+random-state")
    (path / "data.pt").write_bytes(b"data-state")
    (path / "transfer_queue").mkdir()
    (path / "transfer_queue/state").write_bytes(b"queue-state")
    publish_checkpoint(root, step, "run")
    return path


def test_checkpoint_requires_complete_snapshot_and_detects_corruption(tmp_path):
    path = snapshot(tmp_path)
    assert committed_checkpoint(tmp_path, "run") == path
    with pytest.raises(ValueError, match="identity"):
        committed_checkpoint(tmp_path, "other-run")
    (path / "actor/model.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        committed_checkpoint(tmp_path, "run")


def test_incomplete_new_snapshot_does_not_advance_previous_pointer(tmp_path):
    old = snapshot(tmp_path)
    (tmp_path / "global_step_5").mkdir()
    with pytest.raises(ValueError):
        publish_checkpoint(tmp_path, 5, "run")
    assert committed_checkpoint(tmp_path, "run") == old


def test_no_restart_without_complete_training_snapshot(tmp_path):
    with pytest.raises(RuntimeError, match="no complete"):
        supervise([sys.executable, "-c", "raise SystemExit(79)"], tmp_path, "run", 2)


def test_configuration_failures_do_not_trigger_restart(tmp_path):
    assert supervise([sys.executable, "-c", "raise SystemExit(2)"], tmp_path, "run", 2) == 2


def test_process_recovery_budget_is_bounded(tmp_path):
    snapshot(tmp_path)
    counter = tmp_path / "counter"
    code = (
        "from pathlib import Path; "
        f"p=Path({str(counter)!r}); p.write_text(str(int(p.read_text())+1) if p.exists() else '1'); "
        "raise SystemExit(79)"
    )
    assert supervise([sys.executable, "-c", code], tmp_path, "run", 2) == 79
    assert counter.read_text() == "3"
