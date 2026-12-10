# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve the frozen core, with only its explicit dependency override policy."""

import argparse
import json
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def inspect_environment(dependency_metadata=()):
    distributions = {canonicalize_name(dist.metadata["Name"]): dist for dist in metadata.distributions()}
    versions = {name: dist.version for name, dist in distributions.items()}
    environment = {**default_environment(), "extra": ""}
    issues = []
    for name, dist in distributions.items():
        requirements = dist.requires or []
        for entry in dependency_metadata:
            if canonicalize_name(entry["name"]) == name and entry.get("version", dist.version) == dist.version:
                requirements = entry["requires-dist"]
                break
        for raw in requirements:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate(environment):
                continue
            dependency = canonicalize_name(requirement.name)
            installed = versions.get(dependency)
            if installed is None or (
                requirement.specifier and not requirement.specifier.contains(installed, prereleases=True)
            ):
                issues.append({"package": name, "requires": raw, "dependency": dependency, "installed": installed})
    return versions, issues


def policy_exceptions(issues, overrides, environment):
    accepted = []
    for issue in issues:
        for raw in overrides:
            requirement = Requirement(raw)
            if (
                canonicalize_name(requirement.name) == issue["dependency"]
                and (not requirement.marker or requirement.marker.evaluate(environment))
                and issue["installed"] is not None
                and requirement.specifier.contains(issue["installed"], prereleases=True)
            ):
                accepted.append({**issue, "core_override": raw})
                break
        else:
            raise RuntimeError(f"Frozen core has an unexplained dependency issue: {issue}")
    return accepted


def verify_unchanged(snapshot, versions, issues):
    changed = {
        name: (version, versions.get(name))
        for name, version in snapshot["versions"].items()
        if versions.get(name) != version
    }
    if changed:
        raise RuntimeError(f"Frozen core packages changed: {changed}")
    before = {json.dumps(issue, sort_keys=True) for issue in snapshot["issues"]}
    added = [issue for issue in issues if json.dumps(issue, sort_keys=True) not in before]
    if added:
        raise RuntimeError(f"Extensions introduced new dependency issues: {added}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "verify"))
    parser.add_argument("--core", type=Path, default=Path("/workspace/verl/pyproject.toml"))
    parser.add_argument("--state", type=Path, default=Path("/opt/recoverable-rl-core-stack.json"))
    args = parser.parse_args()
    if args.action == "snapshot":
        policy = tomllib.loads(args.core.read_text())["tool"]["uv"]
        dependency_metadata = policy.get("dependency-metadata", [])
        versions, issues = inspect_environment(dependency_metadata)
        exceptions = policy_exceptions(
            issues, policy.get("override-dependencies", []), {**default_environment(), "extra": ""}
        )
        args.state.write_text(
            json.dumps(
                {
                    "versions": versions,
                    "issues": issues,
                    "core_override_exceptions": exceptions,
                    "core_dependency_metadata": dependency_metadata,
                },
                indent=2,
            )
            + "\n"
        )
        print(json.dumps({"core_override_exceptions": exceptions}, indent=2))
    else:
        snapshot = json.loads(args.state.read_text())
        versions, issues = inspect_environment(snapshot["core_dependency_metadata"])
        verify_unchanged(snapshot, versions, issues)
        print(
            "Frozen core unchanged; no new dependency issues; "
            f"{len(snapshot['issues'])} core policy exceptions recorded"
        )


if __name__ == "__main__":
    main()
