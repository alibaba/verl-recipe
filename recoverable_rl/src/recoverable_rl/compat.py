# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The only adapter for Ray's currently decorated upstream TaskRunnerV1."""


def task_runner_base():
    from verl.trainer.main_ppo import TaskRunnerV1

    metadata = getattr(TaskRunnerV1, "__ray_metadata__", None)
    base = getattr(metadata, "modified_class", None)
    if not isinstance(base, type):
        raise RuntimeError("Unsupported TaskRunnerV1/Ray API; validate this upstream version before upgrading")
    return base
