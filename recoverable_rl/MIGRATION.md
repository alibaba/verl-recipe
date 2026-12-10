# Consolidating external Agent recipes

The `release-remote-agent-rl` branch now uses `recoverable_rl_remote_agent` as its
shared AgentLoop. The original tree is preserved without modification at
[`codex/preserve-remote-agent`](https://github.com/alibaba/verl-recipe/tree/codex/preserve-remote-agent),
commit `6ea9378c1a0638de8ae2f7c98c10ae8740073ae7`.
The existing upstream PR branch `feat/add-agentic-training-example` is unchanged.

## Entry points

| Previous | Replacement |
| --- | --- |
| `recipe.agentic.agentic_main`, `recipe.agentic.agentic_disagg_main`, `remote_agent.main` | `recoverable_rl.agent_train` with a native V1 trainer/backend; `recoverable_rl.train` for managed recovery |
| `default_agent_loop=remote_agent` | `default_agent_loop=recoverable_rl_remote_agent` |
| Old proxy startup/registration | Per-attempt `SessionGateway`, started by the AgentLoop |
| Local Harbor Trial / `HarborRunner` | Harbor Server `/api/v1/runs`; deploy the Agent and its environment on that Server |
| `ExternalAgentRunner` / `ExampleRunner` | A Server-side Agent implementation, or a custom `remote.AgentClient` selected by `client_class` |
| Local dataset builders in both recipes | `python -m recoverable_rl.dataset`, using the Harbor training SDK |
| `train_agentic_ack_external.sh` | `train_recoverable_ack_external.sh` |
| External Megatron + SGLang Agent RL | `train_recoverable_remote.sh` |

## Config

Agent-only registration is `VERL_USE_EXTERNAL_MODULES=recoverable_rl.register_agent`.
Keep other backend registration modules in the comma-separated value. The managed
vLLM runtime uses `recoverable_rl.register` instead.

Move recipe settings into `actor_rollout_ref.rollout.custom.recoverable_rl`:

| New field | Purpose |
| --- | --- |
| `run_id`, `state_dir` | Stable run identity and shared durable state directory |
| `harbor_url`, `agent_name`, `agent_kwargs` | Server address and selected Agent |
| `model_name` | Model name passed to the Agent (default `openai/policy`) |
| `sandbox_mode=server` | Use the Server's configured environment |
| `sandbox_mode=claim`, `task_pools` | Route each task ID to an ACS Sandbox pool prefix |
| `environment_kwargs` | Server-allowed environment overrides |
| `client_class` | Optional platform client implementing submit/query reconciliation |

Old `PROXY_SERVER_URL`, `LLM_PROXY_IP`, `runner.name`, `runner.kwargs`, and
`agent_loop_config_path` values do not select the new implementation. Remove
those overrides and set `RECOVERABLE_RL_GATEWAY_HOST` only when the default worker
node address is unsuitable. Standalone WebSocket proxy, local Trial execution,
legacy job-submission SDK and the old Perfetto/timed-trainer UI are preserved on
the legacy branch; this migration does not recreate those entry points.

Every row needs an absolute `extra_info.task_path` and stable `extra_info.task_id`.
Rebuild old parquet files with the shared dataset adapter if they only contain
`instance_id`/`local_task_path`. Do not mix the old proxy's session records with
new attempt state or reuse an existing run ID for unrelated training.

## Behavior changes

- A model call produces its own training sequence containing exact prompt and
  generated tokens, logprobs and policy version.
- Completed zero-reward tasks remain valid. Infrastructure failures are reported
  as failures; they are no longer converted to EOS-only samples.
- A lost submission reply fences the run until reconciled. The synchronous Harbor
  API does not guarantee query-by-attempt, so automatic POST retries are disabled.
- One attempt permits one outstanding model call. SSE is buffered until the turn
  record is durable; true token streaming and concurrent subagents need additional
  implementation.
- `agent_train` preserves the chosen trainer/backend and does not enable automatic
  inference/job recovery. Full recovery remains limited to the managed FSDP2/vLLM
  configuration, with its documented core patches and durable checkpoints.

The consolidation imports runtime implementation from recipe source
`6c7301ed707ed0c7929dfaeb7040d86c01801260`. Internal CI configuration, cluster
manifests, experiment archives and private image defaults are not part of this
public recipe. Existing cluster experiments were not re-run by this migration.
