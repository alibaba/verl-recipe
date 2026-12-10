# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native V1 AgentLoop returning one exact training sequence per real model call."""

import os
import time

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.utils.import_utils import load_class_from_fqn

from .config import recipe_config
from .gateway import SessionGateway
from .remote import (
    AmbiguousRun,
    HarborClient,
    InvalidRun,
    RemoteExecutor,
    check_ambiguous_run,
    flag_ambiguous_run,
    verified_reward,
)
from .state import ArtifactStore, digest


@register("recoverable_rl_remote_agent")
class RecoverableRemoteAgentLoop(AgentLoopBase):
    merges_context_messages = False

    async def run(self, sampling_params, **kwargs):
        settings = recipe_config(self.config)
        task = kwargs.get("extra_info", {}).get("task_path")
        task_id = kwargs.get("extra_info", {}).get("task_id")
        if not task or not task_id:
            raise ValueError("Each dataset row needs extra_info.task_id and extra_info.task_path")
        if "uid" not in kwargs or "session_id" not in kwargs or "global_steps" not in kwargs:
            raise ValueError("Use the native V1 TransferQueue AgentLoopManager")
        attempt_id = digest(
            {
                "run": settings.run_id,
                "uid": kwargs["uid"],
                "session": kwargs["session_id"],
                "step": kwargs["global_steps"],
                "task": task_id,
                "sampling": sampling_params,
            }
        )
        store = ArtifactStore(settings.state_dir)
        check_ambiguous_run(store, settings.run_id)
        submission = store.get(f"{attempt_id}/submitted")
        previous_execution = submission is not None and submission.get("execution_id") != settings.execution_id
        parser = ToolParser.get_tool_parser(self.rollout_config.multi_turn.format, self.tokenizer)
        params = dict(sampling_params)
        if parser.stop_token_ids:
            params["stop_token_ids"] = list(parser.stop_token_ids)
        gateway = SessionGateway(
            attempt_id,
            store,
            self.tokenizer,
            self.server_manager.generate,
            params,
            prompt_length=self.rollout_config.prompt_length,
            response_length=self.rollout_config.response_length,
            tool_parser=parser,
        )
        client_class = (
            load_class_from_fqn(settings.client_class, "AgentClient") if settings.client_class else HarborClient
        )
        executor = RemoteExecutor(
            store, client_class(settings.harbor_url, settings.transport_timeout), execution_id=settings.execution_id
        )
        began = time.monotonic()
        try:
            if store.get(f"{attempt_id}/result") is None and store.get(f"{attempt_id}/submitted") is None:
                public_host = os.environ.get("RECOVERABLE_RL_GATEWAY_HOST") or os.environ.get("POD_IP")
                if not public_host:
                    import ray

                    public_host = ray.util.get_node_ip_address()
                proxy_url = await gateway.start(public_host)
            else:
                # A restarted Gateway cannot silently replace the endpoint of a live attempt.
                proxy_url = None
            environment = dict(settings.environment_kwargs)
            if settings.sandbox_mode == "claim":
                if task_id not in settings.task_pools:
                    raise ValueError(f"No ACS Sandbox pool mapping for task {task_id}")
                # Claim mode is configured by the Server; only send its allowed pool override.
                environment.update(sandboxset_prefix=settings.task_pools[task_id])
            payload = {
                "job_id": settings.run_id,
                "task_id": task_id,
                "agent": {
                    "name": settings.agent_name,
                    "model_name": settings.model_name,
                    "llm_proxy_url": proxy_url,
                    "kwargs": settings.agent_kwargs,
                },
                "environment_kwargs": environment,
                "verifier": {"disable": False},
            }
            result = await executor.execute(attempt_id, task, payload)
            reward = verified_reward(result, settings.reward_key)
        except AmbiguousRun:
            flag_ambiguous_run(store, settings.run_id, attempt_id)
            raise
        finally:
            await gateway.stop()
        turns = gateway.saved_turns(store, attempt_id)
        if not turns:
            raise ValueError("Completed task has no durable behavior token records")
        if (
            previous_execution
            and settings.restore_policy_version is not None
            and any(turn["max_global_steps"] > settings.restore_policy_version for turn in turns)
        ):
            raise InvalidRun(
                "A pre-recovery task used a policy newer than the restored snapshot; preserve and exclude it"
            )
        outputs = []
        for index, turn in enumerate(turns):
            # Do not decode/re-encode past generations to fake a continuous-token trajectory.
            outputs.append(
                AgentLoopOutput(
                    prompt_ids=turn["prompt_ids"],
                    response_ids=turn["response_ids"],
                    response_mask=[1] * len(turn["response_ids"]),
                    response_logprobs=turn["logprobs"],
                    reward_score=reward,
                    num_turns=2,
                    metrics=AgentLoopMetrics(generate_sequences=turn.get("generate_seconds", 0.0)),
                    extra_fields={
                        "attempt_id": attempt_id,
                        "server_run_id": result["run_id"],
                        "task_id": task_id,
                        "turn_index": index,
                        "agent_wall_seconds": time.monotonic() - began,
                        "min_global_steps": turn["min_global_steps"],
                        "max_global_steps": turn["max_global_steps"],
                        "reward_extra_info": {settings.reward_key: reward},
                    },
                )
            )
        store.put(f"{attempt_id}/ready", {"turns": len(turns), "result_digest": digest(result)})
        # TQ owns sample commit and Trainer owns consumption; READY does not mean optimizer committed.
        return outputs
