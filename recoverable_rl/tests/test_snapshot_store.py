# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import io
import random

import pytest
import torch

from recoverable_rl.snapshot_store import (
    ChunkReader,
    ChunkWriter,
    SnapshotStore,
    descriptor_store,
    read_descriptor,
)
from recoverable_rl.state import atomic_json


def save_bytes(store, data, previous=None, **options):
    with store.lock:
        writer = ChunkWriter(store, chunk_bytes=65536, previous=previous, **options)
        for offset in range(0, len(data), 12345):
            writer.write(data[offset : offset + 12345])
        return writer.finish()


def test_lossless_delta_reuses_blocks_and_reduces_sparse_write(tmp_path):
    store = SnapshotStore(tmp_path)
    raw = random.Random(3).randbytes(4 * 65536)
    first = save_bytes(store, raw)
    changed = bytearray(raw)
    changed[15] ^= 123
    second = save_bytes(store, changed, first)
    assert second["metrics"]["reused_blocks"] == 3
    assert second["metrics"]["xor_blocks"] == 1
    assert second["metrics"]["written_bytes"] < first["metrics"]["written_bytes"] / 100
    reader = ChunkReader(store, second)
    reader.verify()
    assert reader.read() == changed


def test_dense_changes_fall_back_to_full_blocks(tmp_path):
    store = SnapshotStore(tmp_path)
    first = save_bytes(store, random.Random(1).randbytes(65536))
    raw = random.Random(2).randbytes(65536)
    second = save_bytes(store, raw, first)
    assert store._record(second["chunks"][0])[0]["codec"] == "raw"
    assert ChunkReader(store, second).read() == raw


def test_dependency_depth_is_bounded_and_full_save_compacts(tmp_path):
    store = SnapshotStore(tmp_path)
    raw = bytearray(random.Random(2).randbytes(65536))
    previous = None
    for index in range(9):
        raw[index] ^= 127
        previous = save_bytes(store, raw, previous, max_depth=2)
        assert store._record(previous["chunks"][0])[0]["depth"] <= 2
        assert ChunkReader(store, previous).read() == raw
    full = save_bytes(store, raw, previous, full=True)
    assert store._record(full["chunks"][0])[0]["depth"] == 0


def test_torch_roundtrip_preserves_bf16_nan_and_optimizer_bytes(tmp_path):
    store = SnapshotStore(tmp_path)
    # Include signed zeros and NaN payloads: arithmetic deltas cannot guarantee these bits.
    bits = torch.tensor([0, -32768, 32705, 32640, -128, 1], dtype=torch.int16)
    state = {"weights": bits.view(torch.bfloat16), "optimizer": {"m": torch.randn(1000), "step": torch.tensor(7)}}
    with store.lock:
        writer = ChunkWriter(store, chunk_bytes=65536)
        torch.save(state, writer)
        descriptor = writer.finish()
    reader = ChunkReader(store, descriptor)
    reader.verify()
    result = torch.load(reader, weights_only=False)
    assert torch.equal(result["weights"].view(torch.int16), bits)
    assert torch.equal(result["optimizer"]["m"], state["optimizer"]["m"])
    assert result["optimizer"]["step"].item() == 7


def test_seekable_reader_matches_file_semantics(tmp_path):
    raw = random.Random(1).randbytes(200000)
    store = SnapshotStore(tmp_path)
    descriptor = save_bytes(store, raw)
    reader, reference = ChunkReader(store, descriptor), io.BytesIO(raw)
    rng = random.Random(3)
    for _ in range(50):
        offset, length = rng.randrange(len(raw) + 100), rng.randrange(50000)
        assert reader.seek(offset) == reference.seek(offset)
        assert reader.read(length) == reference.read(length)
    with pytest.raises(ValueError):
        reader.seek(-1)


def test_corrupt_or_missing_base_fails_before_returning_data(tmp_path):
    store = SnapshotStore(tmp_path)
    raw = bytearray(random.Random(1).randbytes(65536))
    first = save_bytes(store, raw)
    raw[20] ^= 1
    second = save_bytes(store, raw, first)
    base = store.path(first["chunks"][0])
    base.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        ChunkReader(store, second).read()
    base.unlink()
    with pytest.raises(FileNotFoundError):
        ChunkReader(store, second).read()


def test_gc_keeps_transitive_bases_and_removes_only_unreferenced_objects(tmp_path):
    store = SnapshotStore(tmp_path / "objects")
    raw = bytearray(random.Random(1).randbytes(65536))
    first = save_bytes(store, raw)
    raw[5] ^= 7
    second = save_bytes(store, raw, first)
    orphan = save_bytes(store, b"unused data")
    path = tmp_path / "descriptor.json"
    atomic_json(path, second)
    with store.lock:
        assert store.collect([path]) == 1
    assert store.path(first["chunks"][0]).exists()
    assert not store.path(orphan["chunks"][0]).exists()
    assert ChunkReader(store, second).read() == raw


@pytest.mark.parametrize("reference", ["../outside", "/tmp/outside", ".recoverable_rl_objects/../../outside"])
def test_store_reference_cannot_escape_run_directory(tmp_path, reference):
    with pytest.raises(ValueError):
        descriptor_store(tmp_path, {"store": reference})


def test_invalid_descriptor_and_symlink_are_rejected(tmp_path):
    path = tmp_path / "descriptor"
    atomic_json(path, {"format": "other"})
    with pytest.raises(ValueError):
        read_descriptor(path)
    (tmp_path / "link").symlink_to(path)
    with pytest.raises(ValueError):
        read_descriptor(tmp_path / "link")
