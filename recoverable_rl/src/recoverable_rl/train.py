# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Use TaskRunnerV1 hooks rather than maintaining a copy of its training lifecycle."""

import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import hydra
import ray
from omegaconf import OmegaConf, open_dict
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config

from .checkpoint import activate_recovery_checkpoint, committed_checkpoint
from .compat import task_runner_base
from .config import recipe_config
from .control import ControlPhase
from .model_cache import ModelCache, ModelManifest
from .model_loading import (
    check_model_loading_dependencies,
    configure_model_loading,
    model_loading_env,
    validate_model_loading,
)
from .recovery import RecoveryRequired, RolloutSupervisor, recoverable_error
from .remote import check_ambiguous_run
from .state import ArtifactStore, atomic_json


def validate(config):
    settings = recipe_config(config)
    if settings.incremental_checkpoint.enabled:
        from .checkpoint_coordinator import configure_checkpointing

        configure_checkpointing(config, settings)
    rollout = config.actor_rollout_ref.rollout
    validate_model_loading(settings, rollout)
    if config.trainer.v1.trainer_mode != "separate_async" or config.actor_rollout_ref.hybrid_engine:
        raise ValueError("Use V1 separate_async with hybrid_engine=false")
    if rollout.name != "recoverable_rl" or rollout.agent.default_agent_loop != "recoverable_rl_remote_agent":
        raise ValueError("Select both recoverable RL extension points explicitly")
    if rollout.checkpoint_manager_class != "recoverable_rl.transfer.RecoverableCheckpointManager":
        raise ValueError("The acknowledged weight publication manager is required")
    if rollout.checkpoint_engine.backend != "nccl":
        raise ValueError("This recipe initially accepts dense NCCL only; other transports need GPU acceptance")
    if config.trainer.v1.separate_async.hybrid_rollout.enable_switch:
        raise ValueError("Hybrid GPU switching has a separate recovery owner and is not supported")
    if settings.rollout_recovery and config.trainer.v1.separate_async.parameter_sync_step != 1:
        raise ValueError("In-place recovery requires sync every step so the stable weight source matches its version")
    if settings.rollout_recovery and not rollout.checkpoint_engine.engine_kwargs.get("nccl", {}).get("rebuild_group"):
        raise ValueError("In-place recovery requires rebuilding the NCCL group after each completed transfer")
    actor = config.actor_rollout_ref.actor
    if (
        actor.strategy != "fsdp2"
        or actor.fsdp_config.strategy != "fsdp2"
        or actor.fsdp_config.model_dtype not in ("bf16", "bfloat16")
    ):
        raise ValueError("Initial acceptance target is FSDP2/BF16")
    if actor.checkpoint.get("async_save", False) and not settings.incremental_checkpoint.enabled:
        raise ValueError("Durable snapshots require synchronous checkpoint writes")
    if not {"model", "optimizer", "extra"}.issubset(actor.checkpoint.save_contents):
        raise ValueError("Checkpoint must include model, optimizer and extra state")
    if not {"model", "optimizer", "extra"}.issubset(actor.checkpoint.load_contents):
        raise ValueError("Restore must include model, optimizer and extra state")
    if config.trainer.del_local_ckpt_after_load or config.trainer.get("remove_previous_ckpt_in_save", False):
        raise ValueError("Durable recovery cannot delete its current committed snapshot")
    keep = config.trainer.max_actor_ckpt_to_keep
    if keep is not None and keep < 2:
        raise ValueError("Keep at least two actor snapshots so a failed save cannot delete the recovery source")
    model = config.actor_rollout_ref.model
    if model.get("lora_rank", 0) > 0 or (model.get("lora") or {}).get("rank", 0) > 0:
        raise ValueError("This BF16 full-parameter recipe has not accepted LoRA synchronization")
    if config.algorithm.adv_estimator != "grpo":
        raise ValueError("Initial recipe supports GRPO")
    if rollout.n < 2:
        raise ValueError("Set rollout.n to the intended GRPO group size, at least two")
    if (settings.rollout_recovery or os.environ.get("RECOVERABLE_RL_SUPERVISED")) and config.trainer.save_freq <= 0:
        raise ValueError("Automatic recovery requires a positive checkpoint save frequency")
    if config.distillation.enabled or config.reward.reward_model.enable:
        raise ValueError("This per-call remote trajectory path does not yet support teacher/reward models")
    return settings


def _stage_on_node(manifest, root, workers):
    return str(ModelCache(root, workers).stage(ModelManifest.model_validate(manifest)))


def _verify_storage_on_node(probes, nonce):
    node_id = ray.get_runtime_context().get_node_id()
    acknowledgements = []
    for probe in probes:
        path = Path(probe)
        if json.loads(path.read_bytes()) != {"nonce": nonce}:
            raise ValueError("Storage path is not the shared driver volume")
        acknowledgement = path.with_name(f"{path.name}-{node_id}")
        atomic_json(acknowledgement, {"nonce": nonce, "node": node_id})
        acknowledgements.append(str(acknowledgement))
    return acknowledgements


class RecoverableTaskRunner(task_runner_base()):
    def run(self, config):
        settings = validate(config)
        configure_model_loading(settings, config.actor_rollout_ref.rollout)
        os.environ["RECOVERABLE_RL_STATE_DIR"] = settings.state_dir
        self.initialization_phase = ControlPhase("initialization")
        self.initialization_phase.begin()
        nodes = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        if settings.modelexpress.enabled:
            check = ray.remote(num_cpus=1)(check_model_loading_dependencies)
            ray.get(
                [
                    check.options(
                        scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                            node["NodeID"], soft=False
                        )
                    ).remote()
                    for node in nodes
                ]
            )
        nonce, probes, acknowledgements = uuid4().hex, [], []
        for root in (Path(settings.state_dir), Path(config.trainer.default_local_dir)):
            probe = root / f".storage-probe-{nonce}"
            atomic_json(probe, {"nonce": nonce})
            probes.append(str(probe))
        verify = ray.remote(num_cpus=1)(_verify_storage_on_node)
        try:
            refs = [
                verify.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node["NodeID"], soft=False
                    )
                ).remote(probes, nonce)
                for node in nodes
            ]
            acknowledgements = ray.get(refs)
            for group in acknowledgements:
                for path in group:
                    if json.loads(Path(path).read_bytes())["nonce"] != nonce:
                        raise ValueError("Worker storage writes are not visible to the driver")
        finally:
            for probe in probes:
                Path(probe).unlink(missing_ok=True)
            for group in acknowledgements:
                for path in group:
                    Path(path).unlink(missing_ok=True)
        if settings.model_manifest:
            manifest = ModelManifest.model_validate(json.loads(Path(settings.model_manifest).read_bytes()))
            stage = ray.remote(num_cpus=1)(_stage_on_node)
            refs = [
                stage.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node["NodeID"], soft=False
                    )
                ).remote(manifest.model_dump(), settings.model_cache_root, settings.download_workers)
                for node in nodes
            ]
            paths = ray.get(refs)
            if not paths or len(set(paths)) != 1:
                raise ValueError("Every consumer node needs the same verified model cache path")
            config.actor_rollout_ref.model.path = paths[0]
        root = Path(config.trainer.default_local_dir)
        if not root.is_absolute():
            raise ValueError("Checkpoint root must be an absolute durable POSIX volume path")
        checkpoint = committed_checkpoint(root, settings.run_id)
        if checkpoint:
            activate_recovery_checkpoint(root, checkpoint, settings.run_id)
            config.trainer.resume_mode = "resume_path"
            config.trainer.resume_from_path = str(checkpoint)
            with open_dict(config):
                config.actor_rollout_ref.rollout.custom.recoverable_rl.restore_policy_version = int(
                    checkpoint.name.removeprefix("global_step_")
                )
        elif (root / "latest_checkpointed_iteration.txt").exists():
            raise ValueError("Existing checkpoint lacks a verified manifest; explicit migration is required")
        else:
            config.trainer.resume_mode = "disable"
        try:
            return super().run(config)
        except Exception as error:
            if self.trainer and any(
                getattr(getattr(self.trainer, name, None), "failed", False)
                for name in ("checkpoint_manager", "standalone_checkpoint_manager")
            ):
                raise RecoveryRequired("Weight communication failed; the old group cannot be retried") from error
            raise
        finally:
            if self.trainer:
                try:
                    if settings.incremental_checkpoint.enabled:
                        self.trainer.checkpoint_callback.close()
                finally:
                    self.trainer.runtime_extensions.close()
                    for name in ("checkpoint_manager", "standalone_checkpoint_manager"):
                        manager = getattr(self.trainer, name, None)
                        if manager:
                            manager.close()

    def init_agent_loop_manager(self):
        self.trainer.register_runtime_extension(RolloutSupervisor(self.trainer, recipe_config(self.config)))
        if recipe_config(self.config).incremental_checkpoint.enabled:
            self.trainer.register_runtime_extension(self.trainer.checkpoint_callback)
        result = super().init_agent_loop_manager()
        self.initialization_phase.end()
        return result


@hydra.main(config_path="configs", config_name="nvidia", version_base=None)
def main(config):
    owner = os.environ.get("RECOVERABLE_RL_ATTEMPT_ID") or uuid4().hex
    os.environ["RECOVERABLE_RL_ATTEMPT_ID"] = owner
    namespace = f"recoverable_rl_{owner}"
    os.environ["TQ_RAY_NAMESPACE"] = namespace
    with open_dict(config):
        config.actor_rollout_ref.rollout.custom.recoverable_rl.execution_id = owner
    settings = validate(config)
    configure_model_loading(settings, config.actor_rollout_ref.rollout)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    check_ambiguous_run(ArtifactStore(settings.state_dir), settings.run_id)
    modules = [item for item in os.getenv("VERL_USE_EXTERNAL_MODULES", "").split(",") if item]
    if "recoverable_rl.register" not in modules:
        modules.append("recoverable_rl.register")
    os.environ["VERL_USE_EXTERNAL_MODULES"] = ",".join(modules)
    os.environ["RECOVERABLE_RL_STATE_DIR"] = settings.state_dir
    # Driver, TaskRunner and all child workers must load the same extension wheel.
    import recoverable_rl.register  # noqa: F401

    with open_dict(config):
        env = OmegaConf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars") or {}
        env = dict(env)
        env.update(model_loading_env(settings.modelexpress, environ={**os.environ, **env}))
        env.update(VERL_USE_EXTERNAL_MODULES=",".join(modules), RECOVERABLE_RL_STATE_DIR=settings.state_dir)
        env["TQ_RAY_NAMESPACE"] = namespace
        if owner := os.environ.get("RECOVERABLE_RL_ATTEMPT_ID"):
            env["RECOVERABLE_RL_ATTEMPT_ID"] = owner
        OmegaConf.update(config, "ray_kwargs.ray_init.runtime_env.env_vars", env, merge=False)
        OmegaConf.update(config, "ray_kwargs.ray_init.namespace", namespace, merge=False)
    try:
        if ray.is_initialized():
            raise ValueError("Launch this recipe in its own driver process to preserve namespace fencing")
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(RecoverableTaskRunner))
    except Exception as error:
        if recoverable_error(error):
            ArtifactStore(settings.state_dir).event("trainer", "RESTART_REQUIRED", error_type=type(error).__name__)
            logging.getLogger(__name__).exception("Training attempt requires whole-job recovery")
            raise SystemExit(79) from error
        raise
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
