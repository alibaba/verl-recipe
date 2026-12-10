# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable, fsync-backed artifacts on a POSIX persistent volume."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from filelock import FileLock


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_dir(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


class ArtifactStore:
    """Each logical key is immutable; concurrent equal submissions are idempotent."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.root / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def get(self, key: str):
        path = self.path(key)
        return json.loads(path.read_bytes()) if path.exists() else None

    def put(self, key: str, value):
        path = self.path(key)
        with FileLock(str(path) + ".lock"):
            existing = self.get(key)
            if existing is not None:
                if canonical(existing) != canonical(value):
                    raise ValueError(f"Conflicting immutable artifact: {key}")
                return existing
            atomic_json(path, value)
            return value

    def event(self, domain: str, action: str, **fields) -> None:
        event_id = uuid4().hex
        self.put(
            event_id,
            {
                "schema_version": 1,
                "event_id": event_id,
                "time_ns": time.time_ns(),
                "domain": domain,
                "action": action,
                **fields,
            },
        )
