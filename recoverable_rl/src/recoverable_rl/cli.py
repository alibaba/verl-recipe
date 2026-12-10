# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local asset staging and bounded process supervision with checkpoint verification."""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from .checkpoint import committed_checkpoint
from .control import control_directory
from .model_cache import ModelCache, ModelManifest, file_sha256
from .state import atomic_json


def supervise(command, root, run_id, max_restarts, state_dir=None, control_timeout=600):
    if not command or max_restarts < 0:
        raise ValueError("A command and nonnegative restart budget are required")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # One non-expiring OS owner; a second supervisor cannot overlap the current job.
    with FileLock(str(root / ".supervisor.lock"), timeout=0):
        for attempt in range(max_restarts + 1):
            owner = uuid4().hex
            env = {**os.environ, "RECOVERABLE_RL_ATTEMPT_ID": owner, "RECOVERABLE_RL_SUPERVISED": "1"}
            child = subprocess.Popen(command, start_new_session=True, env=env)
            observed = {}
            try:
                while child.poll() is None:
                    if state_dir:
                        expired = False
                        for path in control_directory(state_dir, owner).glob("*.json"):
                            phase = json.loads(path.read_bytes())
                            key = (str(path), phase["operation_id"])
                            if phase["status"] != "DONE":
                                began = observed.setdefault(key, time.monotonic())
                                expired = expired or time.monotonic() - began > control_timeout
                        if expired:
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait()
                            code = 79
                            break
                    time.sleep(min(0.1, control_timeout / 2))
                else:
                    code = child.returncode
            except BaseException:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
            if code != 79 or attempt == max_restarts:
                return code
            if committed_checkpoint(root, run_id) is None:
                raise RuntimeError("Recovery requested but no complete training snapshot exists")
            print(f"Restoring committed training snapshot; attempt={attempt + 1}", file=sys.stderr)
    return 79


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("--manifest", required=True, type=Path)
    stage.add_argument("--cache-root", required=True, type=Path)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--source", required=True, type=Path)
    manifest.add_argument("--model-id", required=True)
    manifest.add_argument("--revision", required=True)
    manifest.add_argument("--uri-prefix")
    manifest.add_argument("--out", required=True, type=Path)
    export = commands.add_parser("checkpoint-export")
    export.add_argument("--root", required=True, type=Path)
    export.add_argument("--run-id", required=True)
    export.add_argument("--output-root", required=True, type=Path)
    supervisor = commands.add_parser("supervise")
    supervisor.add_argument("--checkpoint-root", required=True, type=Path)
    supervisor.add_argument("--run-id", required=True)
    supervisor.add_argument("--max-restarts", type=int, default=2)
    supervisor.add_argument("--state-dir", type=Path, default=os.environ.get("RECOVERABLE_RL_STATE_DIR"))
    supervisor.add_argument("--control-timeout", type=float, default=600)
    supervisor.add_argument("child", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "stage":
        model = ModelManifest.model_validate(json.loads(args.manifest.read_bytes()))
        print(ModelCache(args.cache_root).stage(model))
    elif args.command == "manifest":
        source = args.source.resolve(strict=True)
        files = []
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError("Model source cannot contain symlinks; materialize the snapshot first")
            if path.is_file():
                relative = str(path.relative_to(source))
                uri = f"{args.uri_prefix.rstrip('/')}/{relative}" if args.uri_prefix else path.as_uri()
                files.append({"path": relative, "uri": uri, "sha256": file_sha256(path), "size": path.stat().st_size})
        value = ModelManifest(model_id=args.model_id, revision=args.revision, files=files)
        atomic_json(args.out, value.model_dump())
    elif args.command == "checkpoint-export":
        from .checkpoint_tools import export_checkpoint

        print(export_checkpoint(args.root, args.run_id, args.output_root))
    else:
        os.environ["RECOVERABLE_RL_RUN_ID"] = args.run_id
        os.environ["RECOVERABLE_RL_CHECKPOINT_DIR"] = str(args.checkpoint_root.resolve())
        command = args.child[1:] if args.child[:1] == ["--"] else args.child
        if args.control_timeout <= 0 or not math.isfinite(args.control_timeout):
            raise ValueError("Control timeout must be finite and positive")
        if not args.state_dir:
            raise ValueError("Provide --state-dir or RECOVERABLE_RL_STATE_DIR for the control-operation watchdog")
        os.environ["RECOVERABLE_RL_STATE_DIR"] = str(args.state_dir.resolve())
        raise SystemExit(
            supervise(
                command,
                args.checkpoint_root,
                args.run_id,
                args.max_restarts,
                state_dir=args.state_dir,
                control_timeout=args.control_timeout,
            )
        )


if __name__ == "__main__":
    main()
