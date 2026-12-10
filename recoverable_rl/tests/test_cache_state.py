# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from recoverable_rl.model_cache import ModelCache, ModelManifest
from recoverable_rl.state import ArtifactStore


def manifest(data=b"weights", **overrides):
    item = dict(path="model.safetensors", uri="file:///source", sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    item.update(overrides)
    return ModelManifest(model_id="test", revision="immutable-sha", files=[item])


def test_cache_concurrent_single_download_and_corruption_quarantine(tmp_path):
    calls = []

    def download(uri, output):
        calls.append(uri)
        output.write_bytes(b"weights")

    cache = ModelCache(tmp_path)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda _: cache.stage(manifest(), download), range(4)))
    assert len(set(paths)) == len(calls) == 1
    (paths[0] / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="quarantine"):
        cache.stage(manifest(), download)
    assert len(calls) == 1


def test_failed_download_never_publishes_and_retry_is_clean(tmp_path):
    cache = ModelCache(tmp_path)
    with pytest.raises(ValueError, match="integrity"):
        cache.stage(manifest(), lambda _, output: output.write_bytes(b"bad"))
    assert not (tmp_path / manifest().key).exists()
    assert not list(tmp_path.glob(".writing-*"))
    result = cache.stage(manifest(), lambda _, output: output.write_bytes(b"weights"))
    assert cache.verify(result, manifest())


@pytest.mark.parametrize("path", ["../outside", "/abs", "a/../outside", "a//b", ".", ".complete.json", "a\\b"])
def test_manifest_rejects_unsafe_paths(path):
    with pytest.raises(ValueError):
        manifest(path=path)


def test_duplicate_model_paths_and_directory_overlap():
    model = manifest().model_dump()
    model["files"].append(dict(model["files"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        ModelManifest.model_validate(model)
    model["files"][1]["path"] += "/child"
    with pytest.raises(ValueError, match="overlaps"):
        ModelManifest.model_validate(model)


def test_immutable_results_are_idempotent_not_overwritable(tmp_path):
    store = ArtifactStore(tmp_path)
    store.put("task/result", {"reward": 0.0})
    assert store.put("task/result", {"reward": 0.0}) == {"reward": 0.0}
    with pytest.raises(ValueError, match="Conflicting"):
        store.put("task/result", {"reward": 1.0})
    assert store.get("task/result") == {"reward": 0.0}


def test_oss_signing_obtains_fresh_credentials_from_the_provider():
    from types import SimpleNamespace

    from recoverable_rl.model_cache import RefreshingOSSProvider

    class Client:
        generation = 0

        def get_credential(self):
            self.generation += 1
            return SimpleNamespace(
                access_key_id=f"test-id-{self.generation}",
                access_key_secret="test-secret",
                security_token=f"test-token-{self.generation}",
            )

    provider = RefreshingOSSProvider.__new__(RefreshingOSSProvider)
    provider.client = Client()
    assert provider.get_credentials().get_access_key_id() == "test-id-1"
    assert provider.get_credentials().get_security_token() == "test-token-2"
