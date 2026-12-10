# Recoverable RL

The shared external-Agent implementation for this branch is
`RecoverableRemoteAgentLoop`, registered as `recoverable_rl_remote_agent`.
The former `agentic` and `remote_agent` recipes are preserved on
[`codex/preserve-remote-agent`](https://github.com/alibaba/verl-recipe/tree/codex/preserve-remote-agent).
See [MIGRATION.md](MIGRATION.md) for configuration changes.

## Two entry points, one AgentLoop

| Entry point | Ownership | Backends |
| --- | --- | --- |
| `python -m recoverable_rl.agent_train` | Agent execution, attempt identity, per-call gateway, durable trajectories; native V1 TaskRunner owns training | Native vLLM/SGLang, or `remote_megatron_sglang` with its own registration |
| `python -m recoverable_rl.train` | Above plus model staging, acknowledged weight publication, checkpoint validation and optional recovery | FSDP2/BF16 + managed vLLM, V1 `separate_async`; dense NCCL; see `configs/runtime.yaml` |

The agent-only entry does not enable the managed rollout or job recovery.
It rejects options that would otherwise suggest those features are active.
It also rejects reusing an earlier execution's run ID, since it cannot reconcile
that execution's trajectories with a Trainer checkpoint. Start a new run ID for
a fresh agent-only launch; use the managed entry for checkpoint recovery.
Importing `recoverable_rl.register_agent` registers only the AgentLoop;
`recoverable_rl.register` additionally registers the managed vLLM rollout.

## Agent execution and data correctness

```text
verl V1 AgentLoopManager / TransferQueue
  -> RecoverableRemoteAgentLoop
       -> RemoteExecutor -> Harbor Server -> Agent + sandbox + verifier
       -> SessionGateway <- Agent's OpenAI chat/completions requests
            -> selected verl LLM client -> inference engine
            -> durable raw tokens, logprobs and policy-version records
  <- one AgentLoopOutput per actual model call, with the verified task reward
```

Each attempt has its own gateway and durable identity derived from the run,
input UID, sample index, step, task and sampling parameters. Generated tokens
are recorded before the HTTP response is returned. Tool/user messages remain
in each call's prompt; generated tokens are never decoded and re-encoded into
a synthetic combined sequence. Zero verifier rewards are valid. Infrastructure
errors and missing/invalid rewards raise errors instead of producing EOS-only
training samples.

The bundled client uses Harbor Server's synchronous multipart `/api/v1/runs`
contract. It never blindly repeats a submission after a lost reply. An unknown
outcome persists a run-level fence and requires reconciliation with the Server.
A platform with durable idempotent submit/query can implement `remote.AgentClient`
and select it through `client_class`.

Text, text content blocks and tool calls are supported. Calls within one attempt
are serial. SSE responses are buffered until the complete turn is recorded.
The gateway must be reachable from the sandbox: by default it advertises the
worker's node address; `RECOVERABLE_RL_GATEWAY_HOST` overrides that address.
It must route back to every worker that may host a gateway. Shared POSIX storage
must support file locking, atomic rename and fsync on all participating workers.

## Install and core compatibility

Use Python 3.12 and install the recipe in every Driver/Worker image:

```bash
uv pip install -e ./recipe/recoverable_rl
# Dataset conversion additionally uses datasets and Alibaba Harbor's training SDK:
uv pip install -e './recipe/recoverable_rl[dataset]'
```

The recipe expects the native V1 TransferQueue manager's multi-output AgentLoop
contract (`uid`, `session_id`, `global_steps`) and inference outputs carrying the
actual policy version in `extra_fields`. An unversioned inference API cannot
supply training trajectories to this loop.

The complete managed runtime was developed against the core revision in
[REQUIRED_VERL.txt](REQUIRED_VERL.txt). Its recipe-owned core patch series is
included in `patches/series`, based on upstream
`ad1bc16836ad07ac349598a1ae1ad26a6c8ada2f`:

```bash
# From a clean verl checkout at the documented base:
while IFS= read -r patch; do
  git am "recipe/recoverable_rl/patches/$patch"
done < recipe/recoverable_rl/patches/series
```

Full recovery requires those runtime hooks and checkpoint selection/state-I/O
contracts. On a newer core, review/drop equivalent patches and run
`scripts/check_upgrade.py` before deployment. The recipe does not patch installed
Python packages at import time.

## Agent-only training

Prepare a Harbor Server with the desired Agent and sandbox implementation.
Export run settings:

```bash
export RECOVERABLE_RL_RUN_ID=my-run
export RECOVERABLE_RL_STATE_DIR=/shared/recoverable-rl/my-run
export HARBOR_SERVER_URL=http://harbor-server:8000
export REMOTE_AGENT_NAME=swe-agent
export VERL_USE_EXTERNAL_MODULES=recoverable_rl.register_agent
```

Each parquet row needs `extra_info.task_id` and an absolute, worker-readable
`extra_info.task_path`. The dataset adapter uses Alibaba Harbor's `harbor.training`
SDK and writes these columns:

```bash
python -m recoverable_rl.dataset --local-dir /datasets/tasks/train \
  --split train --output /datasets/train.parquet
python -m recoverable_rl.dataset --local-dir /datasets/tasks/val \
  --split val --output /datasets/val.parquet
```

The CLI also accepts a published `--dataset-ref` with `--download-dir` and
optional repository `--context`. Install the Alibaba Harbor training SDK
separately; ordinary PyPI Harbor releases may not expose `harbor.training`.

```bash
python -m recoverable_rl.agent_train \
  actor_rollout_ref.model.path=/models/policy \
  data.train_files=/datasets/train.parquet data.val_files=/datasets/val.parquet \
  data.train_batch_size=2 actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  trainer.nnodes=1 trainer.n_gpus_per_node=8
```

The packaged `agent` config uses native SGLang and synchronous V1 training.
Choose other native backends via `actor_rollout_ref.rollout.name`. Model, context,
batch size, parallelism and training schedule must be set for the actual hardware.

`sandbox_mode=server` leaves environment selection to Harbor Server. To use an
ACS Sandbox claim pool, configure the Server's ACKEnvironment for claim mode,
set `sandbox_mode=claim`, and supply `task_pools: {task_id: sandboxset_prefix}`
under `actor_rollout_ref.rollout.custom.recoverable_rl`. The client sends only the
pool override; it does not create pools or emulate ACS APIs.

## External engines

The existing `remote_megatron_sglang` recipe remains responsible for external
engine deployment and weight transport. It now uses this AgentLoop:

```bash
MODEL_PATH=/models/policy TRAIN_FILES=/datasets/train.parquet \
VAL_FILES=/datasets/val.parquet \
bash recipe/remote_megatron_sglang/train_recoverable_remote.sh
```

This selects external Megatron + external SGLang and a CPU-only verl forwarder.
`train_recoverable_ack_external.sh` keeps FSDP training in verl and selects the
external-SGLang-only integration (`WEIGHT_SYNC=nccl|mooncake`). Generation uses
this recipe's CPU proxy replicas. The NCCL path uses its checkpoint manager;
the Mooncake option additionally requires the core's external-SGLang Mooncake
checkpoint integration and Ray receiver placement. The managed vLLM recovery
does not apply to these external engines.

## Full managed runtime

Start from `configs/training_profile.yaml.example`, filling its required model,
data, resources, context and Sandbox pool values. Set a shared
`RECOVERABLE_RL_CHECKPOINT_DIR` in addition to the settings above.

```bash
export VERL_USE_EXTERNAL_MODULES=recoverable_rl.register
recoverable-rl supervise \
  --checkpoint-root "$RECOVERABLE_RL_CHECKPOINT_DIR" \
  --state-dir "$RECOVERABLE_RL_STATE_DIR" --run-id "$RECOVERABLE_RL_RUN_ID" \
  --max-restarts 2 --control-timeout 600 \
  -- python -m recoverable_rl.train --config-dir /profiles --config-name training_profile
```

Managed features include verified model-cache staging, optional ModelExpress
initial rollout loading, weight-sync acknowledgement/state, safe-point replica
replacement, committed job snapshots and optional lossless incremental FSDP
checkpoints. Recovery and incremental storage are disabled by default. ModelExpress
is an NVIDIA rollout initial-load option; it does not replace training-to-rollout
weight synchronization. PPU keeps the vendor Torch/vLLM/PCCL ABI.

`Dockerfile` and `Dockerfile.ppu` use a workspace containing `verl-src/` and
`recipe/`. Supply a compatible digest-pinned `BASE_IMAGE`, `VERL_COMMIT` and
`RECIPE_COMMIT`. The PPU Dockerfile has no private registry default. Harbor Server
runs separately; its Agent/sandbox dependencies belong in its own image.

## Verification

CPU tests cover real HTTP gateway/client behavior with synthetic generation and
Server fixtures, durable token/version records, zero rewards, ambiguous-submit
fencing, storage/checkpoint protocols, configuration and import isolation.
They do not establish GPU performance, real ACS execution, or end-to-end
correctness of every external-engine/core-version combination.

```bash
PYTHONPATH=/path/to/verl python -m pytest -q recipe/recoverable_rl/tests
```
