# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "check_frozen_image", Path(__file__).resolve().parents[1] / "scripts/check_frozen_image.py"
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def issue(name="tilelang", version="0.1.15"):
    return {"package": "vllm", "requires": "tilelang==0.1.12", "dependency": name, "installed": version}


def test_only_the_applicable_core_policy_can_explain_a_baseline_conflict():
    environment = {"sys_platform": "linux", "platform_machine": "x86_64", "extra": ""}
    accepted = checker.policy_exceptions([issue()], ["tilelang==0.1.15"], environment)
    assert accepted[0]["core_override"] == "tilelang==0.1.15"
    for policy in [[], ["tilelang==0.1.14"], ["tilelang==0.1.15; platform_machine == 'aarch64'"]]:
        with pytest.raises(RuntimeError, match="unexplained"):
            checker.policy_exceptions([issue()], policy, environment)


def test_extensions_cannot_change_existing_versions_or_introduce_a_new_conflict():
    snapshot = {"versions": {"torch": "2.14.0+cu130", "tilelang": "0.1.15"}, "issues": [issue()]}
    current = {**snapshot["versions"], "modelexpress": "0.8.0"}
    checker.verify_unchanged(snapshot, current, [issue()])
    with pytest.raises(RuntimeError, match="core packages changed"):
        checker.verify_unchanged(snapshot, {**current, "torch": "2.15.0"}, [issue()])
    with pytest.raises(RuntimeError, match="new dependency issues"):
        checker.verify_unchanged(snapshot, current, [issue(), issue("protobuf", "7.0.0")])
    with pytest.raises(RuntimeError, match="core packages changed"):
        checker.verify_unchanged(snapshot, {"torch": "2.14.0+cu130"}, [])


def test_core_dependency_metadata_is_version_scoped_and_does_not_hide_extension_requirements(monkeypatch):
    packages = [
        SimpleNamespace(metadata={"Name": "deep-ep"}, version="1.2.1", requires=["pynvml"]),
        SimpleNamespace(metadata={"Name": "nvidia-ml-py"}, version="13.610.43", requires=[]),
        SimpleNamespace(metadata={"Name": "new-extension"}, version="0.1", requires=["missing-package"]),
    ]
    monkeypatch.setattr(checker.metadata, "distributions", lambda: packages)
    policy = [{"name": "deep-ep", "version": "1.2.1", "requires-dist": []}]
    _, issues = checker.inspect_environment(policy)
    assert [item["dependency"] for item in issues] == ["missing-package"]
    policy[0]["version"] = "1.2.0"
    _, issues = checker.inspect_environment(policy)
    assert {item["dependency"] for item in issues} == {"pynvml", "missing-package"}


def test_an_installed_prerelease_from_the_frozen_lock_is_checked_as_installed(monkeypatch):
    packages = [
        SimpleNamespace(metadata={"Name": "flashinfer-python"}, version="0.6", requires=["cuda-tile>=1.4.0"]),
        SimpleNamespace(metadata={"Name": "cuda-tile"}, version="1.6.0rc5", requires=[]),
    ]
    monkeypatch.setattr(checker.metadata, "distributions", lambda: packages)
    _, issues = checker.inspect_environment()
    assert issues == []
    packages[0].requires = ["cuda-tile>=1.7.0"]
    _, issues = checker.inspect_environment()
    assert issues[0]["installed"] == "1.6.0rc5"
