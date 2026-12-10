# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Use the recoverable agent loop with a separately selected native V1 trainer/backend."""

import os
from uuid import uuid4

import hydra
import ray
from omegaconf import OmegaConf, open_dict
from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config

from .config import recipe_config
from .remote import check_ambiguous_run
from .state import ArtifactStore


def prepare_agent_run(config):
    """Validate agent-only settings and propagate registration/identity to Ray workers."""
    rollout = config.actor_rollout_ref.rollout
    settings = recipe_config(config)
    if rollout.agent.default_agent_loop != "recoverable_rl_remote_agent":
        raise ValueError("Select agent.default_agent_loop=recoverable_rl_remote_agent")
    if rollout.mode != "async" or not rollout.calculate_log_probs:
        raise ValueError("The agent loop requires async rollout with calculate_log_probs=true")
    if config.distillation.enabled or config.reward.reward_model.enable:
        raise ValueError("Per-call remote trajectories do not yet support teacher/reward models")
    if (
        settings.rollout_recovery
        or settings.incremental_checkpoint.enabled
        or settings.modelexpress.enabled
        or settings.model_manifest
        or settings.restore_policy_version is not None
        or rollout.name == "recoverable_rl"
    ):
        raise ValueError("Use recoverable_rl.train for managed rollout, model loading and job recovery")
    if os.environ.get("RECOVERABLE_RL_SUPERVISED"):
        raise ValueError("The whole-job supervisor requires recoverable_rl.train and committed snapshots")
    if ray.is_initialized():
        raise ValueError("Launch in a new driver process to preserve execution namespaces")
    store = ArtifactStore(settings.state_dir)
    check_ambiguous_run(store, settings.run_id)
    owner = uuid4().hex
    # This entry does not reconcile a Trainer checkpoint with old Agent attempts.
    # Reusing an earlier execution's trajectories after starting fresh is unsafe.
    execution_key = f"{settings.run_id}/agent-only-execution"
    if store.get(execution_key) is not None:
        raise ValueError("Agent-only run ID was already used; start a new run or use managed checkpoint recovery")
    store.put(execution_key, {"execution_id": owner})
    namespace = f"recoverable_rl_{owner}"
    runtime_env = OmegaConf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars") or {}
    # Keep backend registrations supplied in either YAML or the shell.
    modules = []
    for value in (runtime_env.get("VERL_USE_EXTERNAL_MODULES", ""), os.getenv("VERL_USE_EXTERNAL_MODULES", "")):
        modules.extend(
            item.strip() for item in value.split(",") if item.strip() and item.strip() != "recoverable_rl.register"
        )
    modules.append("recoverable_rl.register_agent")
    env = dict(runtime_env)
    env.update(
        VERL_USE_EXTERNAL_MODULES=",".join(dict.fromkeys(modules)),
        RECOVERABLE_RL_STATE_DIR=settings.state_dir,
        TQ_RAY_NAMESPACE=namespace,
        RECOVERABLE_RL_ATTEMPT_ID=owner,
    )
    host = os.environ.get("RECOVERABLE_RL_GATEWAY_HOST")
    if host:
        env["RECOVERABLE_RL_GATEWAY_HOST"] = host
    os.environ.update({key: str(value) for key, value in env.items()})
    with open_dict(config):
        rollout.custom.recoverable_rl.execution_id = owner
        OmegaConf.update(config, "ray_kwargs.ray_init.runtime_env.env_vars", env, merge=False)
        OmegaConf.update(config, "ray_kwargs.ray_init.namespace", namespace, merge=False)
    return settings


@hydra.main(config_path="configs", config_name="agent", version_base=None)
def main(config):
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    prepare_agent_run(config)
    # import verl may already have run before this process assembled the env.
    import recoverable_rl.register_agent  # noqa: F401

    run_ppo(config, task_runner_class=TaskRunnerV1)


if __name__ == "__main__":
    main()
