# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless, content-addressed checkpoint blocks with bounded XOR dependencies.

Descriptors describe a seekable torch.save byte stream. Objects are immutable;
unchanged blocks reuse an object, and changed blocks choose raw, zlib or XOR+zlib
by encoded size. No floating-point subtraction or approximate reconstruction.
"""

import hashlib
import io
import json
import os
import re
import struct
import tempfile
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
from filelock import FileLock

from .state import atomic_json, canonical, sync_dir

FORMAT = "recoverable_rl.incremental.v1"
MAX_DEPTH = 32
MAX_CHUNK = 64 * 1024 * 1024
_OBJECT_ID = re.compile(r"[0-9a-f]{64}\Z")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def xor_bytes(left, right):
    return np.bitwise_xor(np.frombuffer(left, dtype=np.uint8), np.frombuffer(right, dtype=np.uint8)).tobytes()


class SnapshotStore:
    def __init__(self, root):
        self.root = Path(root)
        missing = []
        path = self.root
        while not path.exists():
            missing.append(path)
            path = path.parent
        self.root.mkdir(parents=True, exist_ok=True)
        for path in reversed(missing):
            sync_dir(path.parent)
        self.lock = FileLock(str(self.root / ".writer.lock"))

    def path(self, object_id):
        if not isinstance(object_id, str) or not _OBJECT_ID.fullmatch(object_id):
            raise ValueError("Invalid checkpoint object identity")
        path = self.root / object_id[:2] / object_id
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Unsafe checkpoint object path")
        return path

    def _record(self, object_id):
        path = self.path(object_id)
        if path.stat().st_size > MAX_CHUNK + 8192:
            raise ValueError("Oversized checkpoint object")
        record = path.read_bytes()
        if sha256(record) != object_id or len(record) < 4:
            raise ValueError("Corrupt checkpoint object")
        length = struct.unpack(">I", record[:4])[0]
        if not 0 < length <= 4096 or len(record) < 4 + length:
            raise ValueError("Invalid checkpoint object header")
        header = json.loads(record[4 : 4 + length])
        if (
            type(header.get("size")) is not int
            or not 0 < header["size"] <= MAX_CHUNK
            or type(header.get("depth")) is not int
            or not 0 <= header["depth"] <= MAX_DEPTH
        ):
            raise ValueError("Invalid checkpoint block dimensions")
        return header, record[4 + length :]

    def read(self, object_id, ancestors=()):
        if object_id in ancestors or len(ancestors) > MAX_DEPTH:
            raise ValueError("Checkpoint dependency cycle or excessive depth")
        header, payload = self._record(object_id)
        codec = header["codec"]
        if codec == "raw":
            raw = payload
        elif codec in ("zlib", "xor_zlib"):
            decoder = zlib.decompressobj()
            raw = decoder.decompress(payload, header["size"] + 1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError("Invalid compressed checkpoint block")
        else:
            raise ValueError("Unknown checkpoint codec")
        if len(raw) != header["size"]:
            raise ValueError("Checkpoint block length mismatch")
        if codec == "xor_zlib":
            base_header, _ = self._record(header["base"])
            if header["depth"] != base_header["depth"] + 1:
                raise ValueError("Checkpoint dependency depth mismatch")
            base = self.read(header["base"], (*ancestors, object_id))
            if len(base) != len(raw):
                raise ValueError("Checkpoint base size mismatch")
            raw = xor_bytes(raw, base)
        elif header["depth"] != 0 or "base" in header:
            raise ValueError("Unexpected checkpoint dependency")
        if sha256(raw) != header["sha256"]:
            raise ValueError("Checkpoint reconstruction checksum mismatch")
        return raw

    def put(self, raw, previous=None, *, max_depth=8, full=False):
        if not 0 <= max_depth <= MAX_DEPTH or not 0 < len(raw) <= MAX_CHUNK:
            raise ValueError("Invalid checkpoint block configuration")
        raw_hash = sha256(raw)
        base_header = self._record(previous)[0] if previous and not full else None
        if (
            base_header
            and base_header["sha256"] == raw_hash
            and base_header["size"] == len(raw)
            and base_header["depth"] <= max_depth
        ):
            return previous, {"written_bytes": 0, "reused": 1, "codec": "reuse"}
        header = {"codec": "raw", "depth": 0, "size": len(raw), "sha256": raw_hash}
        candidates = [(header, raw), ({**header, "codec": "zlib"}, zlib.compress(raw, level=1))]
        if base_header and base_header["size"] == len(raw) and base_header["depth"] < max_depth:
            delta = xor_bytes(raw, self.read(previous))
            candidates.append(
                (
                    {**header, "codec": "xor_zlib", "base": previous, "depth": base_header["depth"] + 1},
                    zlib.compress(delta, level=1),
                )
            )
        records = []
        for candidate, payload in candidates:
            encoded = canonical(candidate)
            records.append((struct.pack(">I", len(encoded)) + encoded + payload, candidate["codec"]))
        record, codec = min(records, key=lambda item: len(item[0]))
        object_id = sha256(record)
        path = self.path(object_id)
        if path.exists():
            self._record(object_id)
            return object_id, {"written_bytes": 0, "reused": 1, "codec": codec}
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(record)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, path)
            sync_dir(path.parent)
            sync_dir(self.root)
        finally:
            Path(name).unlink(missing_ok=True)
        return object_id, {"written_bytes": len(record), "reused": 0, "codec": codec}

    def collect(self, descriptor_paths):
        """Collect under the writer lock; callers must discover roots while holding it."""
        reachable = set()

        def visit(object_id, ancestors=()):
            if object_id in ancestors or len(ancestors) > MAX_DEPTH:
                raise ValueError("Invalid checkpoint object graph")
            if object_id in reachable:
                return
            header, _ = self._record(object_id)
            reachable.add(object_id)
            if header["codec"] == "xor_zlib":
                visit(header["base"], (*ancestors, object_id))

        for path in descriptor_paths:
            descriptor = read_descriptor(path)
            for object_id in descriptor["chunks"]:
                visit(object_id)
        removed = 0
        for path in self.root.glob("[0-9a-f][0-9a-f]/*"):
            if _OBJECT_ID.fullmatch(path.name) and path.name not in reachable:
                path.unlink()
                removed += 1
                sync_dir(path.parent)
        return removed


def read_descriptor(path):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Unsafe checkpoint descriptor")
    value = json.loads(path.read_bytes())
    size, chunk_size = value.get("size"), value.get("chunk_bytes")
    if (
        value.get("format") != FORMAT
        or type(size) is not int
        or size < 0
        or type(chunk_size) is not int
        or not 1 <= chunk_size <= MAX_CHUNK
        or not isinstance(value.get("chunks"), list)
        or len(value["chunks"]) != (size + chunk_size - 1) // chunk_size
        or not _OBJECT_ID.fullmatch(value.get("sha256", ""))
    ):
        raise ValueError("Invalid checkpoint descriptor")
    for object_id in value["chunks"]:
        if not isinstance(object_id, str) or not _OBJECT_ID.fullmatch(object_id):
            raise ValueError("Invalid checkpoint block reference")
    return value


class ChunkWriter:
    def __init__(self, store, *, chunk_bytes=4 * 1024 * 1024, previous=None, max_depth=8, full=False):
        if not 1 <= chunk_bytes <= MAX_CHUNK:
            raise ValueError("Invalid checkpoint chunk size")
        self.store, self.chunk_bytes = store, chunk_bytes
        self.previous = previous if previous and previous["chunk_bytes"] == chunk_bytes else None
        self.max_depth, self.full = max_depth, full
        self.buffer = bytearray()
        self.chunks, self.position = [], 0
        self.hasher = hashlib.sha256()
        self.metrics = {"written_bytes": 0, "reused_blocks": 0, "xor_blocks": 0}

    def write(self, data):
        view = memoryview(data)
        length = len(view)
        self.hasher.update(view)
        self.position += length
        while view:
            count = min(self.chunk_bytes - len(self.buffer), len(view))
            self.buffer.extend(view[:count])
            view = view[count:]
            if len(self.buffer) == self.chunk_bytes:
                self._emit()
        return length

    def _emit(self):
        if not self.buffer:
            return
        index = len(self.chunks)
        previous = self.previous["chunks"] if self.previous else []
        object_id, metrics = self.store.put(
            bytes(self.buffer),
            previous[index] if index < len(previous) else None,
            max_depth=self.max_depth,
            full=self.full,
        )
        self.chunks.append(object_id)
        self.buffer.clear()
        self.metrics["written_bytes"] += metrics["written_bytes"]
        self.metrics["reused_blocks"] += metrics["reused"]
        self.metrics["xor_blocks"] += metrics["codec"] == "xor_zlib"

    def flush(self):
        # torch.save may flush before finishing; only finish() emits a partial block.
        pass

    def tell(self):
        return self.position

    def finish(self, path=None, **metadata):
        self._emit()
        descriptor = {
            **metadata,
            "format": FORMAT,
            "size": self.position,
            "chunk_bytes": self.chunk_bytes,
            "sha256": self.hasher.hexdigest(),
            "chunks": self.chunks,
            "metrics": self.metrics,
        }
        if path is not None:
            atomic_json(Path(path), descriptor)
        return descriptor


class ChunkReader(io.RawIOBase):
    def __init__(self, store, descriptor):
        super().__init__()
        self.store, self.descriptor = store, descriptor
        self.position = 0
        self.cache = OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.descriptor["size"]}
        if whence not in origins or origins[whence] + offset < 0:
            raise ValueError("Invalid checkpoint seek")
        self.position = origins[whence] + offset
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.descriptor["size"] - self.position)
        size = remaining if size is None or size < 0 else min(size, remaining)
        output = bytearray()
        while len(output) < size:
            index, offset = divmod(self.position, self.descriptor["chunk_bytes"])
            if index not in self.cache:
                raw = self.store.read(self.descriptor["chunks"][index])
                expected = min(
                    self.descriptor["chunk_bytes"],
                    self.descriptor["size"] - index * self.descriptor["chunk_bytes"],
                )
                if len(raw) != expected:
                    raise ValueError("Checkpoint descriptor and block lengths disagree")
                self.cache[index] = raw
                if len(self.cache) > 2:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(index)
            raw = self.cache[index]
            count = min(size - len(output), len(raw) - offset)
            output.extend(raw[offset : offset + count])
            self.position += count
        return bytes(output)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def verify(self):
        original = self.position
        self.seek(0)
        hasher = hashlib.sha256()
        while chunk := self.read(self.descriptor["chunk_bytes"]):
            hasher.update(chunk)
        self.seek(original)
        if hasher.hexdigest() != self.descriptor["sha256"]:
            raise ValueError("Checkpoint stream checksum mismatch")


def descriptor_store(root, descriptor):
    root = Path(root).resolve()
    relative = Path(descriptor.get("store", ""))
    if relative.is_absolute() or not relative.parts or relative.parts[0] != ".recoverable_rl_objects":
        raise ValueError("Invalid checkpoint store reference")
    path = root / relative
    if not path.resolve().is_relative_to(root) or ".." in relative.parts:
        raise ValueError("Unsafe checkpoint store reference")
    return SnapshotStore(path)
