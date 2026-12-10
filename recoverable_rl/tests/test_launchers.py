# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise shell argument/environment boundaries without launching a model or cluster."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def launch_env(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python = bindir / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['CAPTURE']).write_text(json.dumps({"
        "'argv': sys.argv[1:], 'modules': os.environ['VERL_USE_EXTERNAL_MODULES']}))\n"
    )
    python.chmod(0o755)
    return {
        **os.environ,
        "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
        "CAPTURE": str(tmp_path / "argv.json"),
        "MODEL_PATH": "/models/model with spaces",
        "TRAIN_FILES": "/datasets/train.parquet",
        "VAL_FILES": "/datasets/val.parquet",
        "RECOVERABLE_RL_RUN_ID": "run",
        "RECOVERABLE_RL_STATE_DIR": str(tmp_path / "state"),
        "HARBOR_SERVER_URL": "http://harbor:8000",
        "REMOTE_AGENT_NAME": "agent",
        "SGLANG_ENDPOINT": "http://sglang:30000",
        "VERL_USE_EXTERNAL_MODULES": "existing.registration",
    }


@pytest.mark.parametrize(
    "script,transport",
    [
        ("train_recoverable_remote.sh", None),
        ("train_recoverable_ack_external.sh", "nccl"),
        ("train_recoverable_ack_external.sh", "mooncake"),
    ],
)
def test_external_launchers_select_shared_agent_without_changing_engine_owner(launch_env, script, transport):
    root = Path(__file__).resolve().parents[2]
    if transport:
        launch_env["WEIGHT_SYNC"] = transport
    subprocess.run(
        ["bash", str(root / "remote_megatron_sglang" / script), "trainer.total_training_steps=3"],
        env=launch_env,
        check=True,
    )
    captured = json.loads(Path(launch_env["CAPTURE"]).read_text())
    args = captured["argv"]
    assert args[:2] == ["-m", "recoverable_rl.agent_train"]
    assert "actor_rollout_ref.model.path=/models/model with spaces" in args
    assert args[-1] == "trainer.total_training_steps=3"
    assert "recoverable_rl.register_agent" in captured["modules"].split(",")
    assert "existing.registration" in captured["modules"].split(",")
    assert "recoverable_rl.register" not in captured["modules"].split(",")
    if transport == "nccl":
        assert "actor_rollout_ref.rollout.checkpoint_engine.backend=external_sglang_nccl" in args
    elif transport == "mooncake":
        assert "actor_rollout_ref.rollout.checkpoint_engine.backend=mooncake" in args
    else:
        assert "trainer.v1.trainer_mode=remote_megatron_sglang" in args
        assert "actor_rollout_ref.rollout.name=megatron_sglang" in args


def test_external_launcher_rejects_invalid_transport_before_starting_driver(launch_env):
    script = Path(__file__).resolve().parents[2] / "remote_megatron_sglang/train_recoverable_ack_external.sh"
    result = subprocess.run(["bash", str(script)], env={**launch_env, "WEIGHT_SYNC": "invalid"}, capture_output=True)
    assert result.returncode == 2 and not Path(launch_env["CAPTURE"]).exists()
