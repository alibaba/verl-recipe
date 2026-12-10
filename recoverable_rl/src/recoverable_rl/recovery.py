# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Driver-owned rollout recovery at actual V1 safe points, never a second global controller."""

import asyncio
import time

import ray
from verl.trainer.runtime_extension import RuntimeCapability, SafePoint, SafePointDecision
from verl.utils.ray_utils import auto_await

from .remote import check_ambiguous_run
from .state import ArtifactStore


class RecoveryRequired(RuntimeError):
    """The current process group cannot safely continue; restore a committed job snapshot."""


def recoverable_error(error) -> bool:
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(
            error,
            (
                RecoveryRequired,
                ray.exceptions.RayActorError,
                ray.exceptions.WorkerCrashedError,
                ray.exceptions.ObjectLostError,
            ),
        ):
            return True
        error = getattr(error, "cause", None) or getattr(error, "__cause__", None)
    return False


class RolloutSupervisor:
    name = "recoverable_rl.rollout"
    api_version = 1
    required_capabilities = (RuntimeCapability.EVENTS, RuntimeCapability.SAFE_POINTS)

    def __init__(self, trainer, settings):
        self.trainer, self.settings = trainer, settings
        self.store = ArtifactStore(settings.state_dir)
        self.last_poll = 0
        self.restarts = {}
        self.replica_nodes = {}
        self.suspected = {}
        self.routing_ids = {}

    def on_event(self, context, event):
        # Do not publish exception strings, model prompts, environment or credentials.
        self.store.event(
            "trainer",
            event.topic,
            run_id=self.settings.run_id,
            step=event.payload.get("step"),
            error_type=event.payload.get("error_type"),
        )

    def on_safe_point(self, context, safe_point):
        check_ambiguous_run(self.store, self.settings.run_id)
        if self.settings.rollout_recovery and safe_point in (
            SafePoint.BEFORE_FIT,
            SafePoint.STEP_BOUNDARY,
            SafePoint.WAITING_FOR_SAMPLES,
        ):
            if time.monotonic() - self.last_poll >= self.settings.poll_interval:
                self.last_poll = time.monotonic()
                self.poll()
        return SafePointDecision.CONTINUE

    @auto_await
    async def poll(self):
        # The V1 driver reaches this synchronously outside dispatch/weight-update calls.
        manager = self.trainer.standalone_server_manager
        weights = self.trainer.standalone_checkpoint_manager
        try:
            await asyncio.wait_for(weights.wait_for_weight_update(), self.settings.recovery_timeout)
        except Exception as error:
            raise RecoveryRequired("Cannot mutate membership while a previous transfer is unresolved") from error
        for index, replica in enumerate(list(manager.rollout_replicas)):
            try:
                async with asyncio.timeout(self.settings.probe_timeout):
                    health = await asyncio.gather(
                        replica.servers[0].recoverable_rl_health.remote(),
                        *(
                            worker.__ray_call__.remote(lambda _: ray.get_runtime_context().get_node_id())
                            for worker in replica.workers
                        ),
                    )
                    self.replica_nodes[replica.replica_rank] = set(health[1:])
                    self.suspected.pop(replica.replica_rank, None)
            except ray.exceptions.RayActorError:
                # Confirmed actor loss, not a single transport timeout.
                await self.rebuild(index, replica)
            except Exception as error:
                # Unknown engine/transport health is insufficient authorization to kill actors.
                self.store.event(
                    "rollout", "SUSPECTED", replica_rank=replica.replica_rank, error_type=type(error).__name__
                )
                failures = self.suspected.get(replica.replica_rank, 0) + 1
                self.suspected[replica.replica_rank] = failures
                if failures >= self.settings.failure_confirmations:
                    raise RecoveryRequired("Repeated health failures exhausted the confirmation budget") from error

    async def rebuild(self, index, old):
        from .rollout import RecoverableReplica

        manager = self.trainer.standalone_server_manager
        weights = self.trainer.standalone_checkpoint_manager
        count = self.restarts.get(old.replica_rank, 0)
        if count >= self.settings.max_replica_restarts:
            raise RecoveryRequired("Rollout restart budget exhausted")
        self.restarts[old.replica_rank] = count + 1
        endpoints = old.get_request_server_endpoints()
        try:
            async with asyncio.timeout(self.settings.recovery_timeout):
                old_ids = self.routing_ids.get(old.replica_rank, [address for address, _ in endpoints])
                await manager.global_load_balancer.remove_servers.remote(old_ids)
                self.store.event("rollout", "ISOLATED", replica_rank=old.replica_rank, attempt=count + 1)
                alive = {node["NodeID"] for node in ray.nodes() if node["Alive"]}
                lost = self.replica_nodes.get(old.replica_rank, set()) - alive
                if lost:
                    if self.settings.infra_url:
                        from .infra import InfraAdapter
                        from .state import digest

                        for node_id in sorted(lost):
                            operation_id = digest(
                                {
                                    "run": self.settings.run_id,
                                    "node": node_id,
                                    "generation": weights.membership_generation,
                                }
                            )
                            self.store.event(
                                "infra",
                                "REQUESTED",
                                operation_id=operation_id,
                                ray_node_id=node_id,
                                run_id=self.settings.run_id,
                            )
                            await InfraAdapter(self.settings.infra_url).repair(
                                ray_node_id=node_id,
                                operation_id=operation_id,
                                run_id=self.settings.run_id,
                                timeout=self.settings.recovery_timeout,
                            )
                            self.store.event("infra", "READY", operation_id=operation_id, ray_node_id=node_id)
                    raise RecoveryRequired("Node membership changed; recreate placement groups via job recovery")
                # Also remove handles from the local membership before a replacement can be published.
                for actor in [*old.servers, *old.workers]:
                    try:
                        ray.kill(actor, no_restart=True)
                    except ray.exceptions.RayActorError:
                        pass
                new = RecoverableReplica(old.replica_rank, old.config, old.model_config, old.gpus_per_node)
                await new.init_standalone(resource_pool=old.resource_pool)
                manager.rollout_replicas[index] = new
                version = weights.applied_version
                if version is None:
                    raise RecoveryRequired("No acknowledged policy source exists for the replacement")
                # A fresh manager fences the old communication generation; the old manager must be idle.
                weights.close()
                fresh = type(weights)(weights.config, weights.actor_wg, manager.get_replicas())
                self.trainer.standalone_checkpoint_manager = fresh
                await fresh.update_weights(version)
                token_id = self.trainer.tokenizer.bos_token_id
                if token_id is None:
                    token_id = self.trainer.tokenizer.eos_token_id
                if token_id is None:
                    raise RecoveryRequired("Configure a real model probe token before admitting replacement replicas")
                probe = await new.servers[0].generate.remote(
                    request_id=f"recovery-probe-{self.settings.run_id}-{count}",
                    prompt_ids=[token_id],
                    sampling_params={"max_tokens": 1, "temperature": 0, "logprobs": True},
                )
                if not probe.token_ids or probe.extra_fields.get("global_steps") != version:
                    raise RecoveryRequired("Replacement failed the real generation/version probe")
                current = new.get_request_server_endpoints()
                # Router IDs are opaque. Fence late releases even if a replacement reuses the same HTTP port.
                # Keep real addresses below for observability and direct endpoint discovery.
                routes = {f"{address}#generation={fresh.membership_generation}": handle for address, handle in current}
                await manager.global_load_balancer.add_servers.remote(routes)
                self.routing_ids[new.replica_rank] = list(routes)
                all_endpoints = [
                    endpoint for item in manager.get_replicas() for endpoint in item.get_request_server_endpoints()
                ]
                manager.server_addresses = [address for address, _ in all_endpoints]
                manager.server_handles = [handle for _, handle in all_endpoints]
                self.store.event(
                    "rollout",
                    "SERVING",
                    replica_rank=new.replica_rank,
                    generation=fresh.membership_generation,
                    policy_version=version,
                )
        except BaseException as error:
            self.store.event("rollout", "FAILED", replica_rank=old.replica_rank, error_type=type(error).__name__)
            if isinstance(error, asyncio.CancelledError):
                raise
            raise RecoveryRequired(
                "Replica rebuild failed; restore the whole job rather than reuse a dirty group"
            ) from error
