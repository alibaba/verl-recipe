#!/usr/bin/env bash
# FSDP training inside verl; CPU proxy replicas route to external SGLang.
# The core must honor rollout.checkpoint_manager_class (see the patch series).
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH}"
: "${SGLANG_ENDPOINT:?Set the existing SGLang HTTP endpoint}"
: "${TRAIN_FILES:?Set TRAIN_FILES to the prepared Harbor parquet}"
: "${VAL_FILES:?Set VAL_FILES to the prepared Harbor parquet}"
: "${RECOVERABLE_RL_RUN_ID:?Set a stable run ID}"
: "${RECOVERABLE_RL_STATE_DIR:?Set shared durable POSIX state storage}"
: "${HARBOR_SERVER_URL:?Set the Harbor Server URL}"
: "${REMOTE_AGENT_NAME:?Set the Server agent name}"

export VERL_USE_EXTERNAL_MODULES="${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}recipe.remote_megatron_sglang.rollout_replica,recoverable_rl.register_agent"
export MEGATRON_SGLANG_ENDPOINTS="${SGLANG_ENDPOINT}"
SYNC_ARGS=()
case "${WEIGHT_SYNC:-nccl}" in
  nccl)
    SYNC_ARGS+=(
      actor_rollout_ref.rollout.checkpoint_engine.backend=external_sglang_nccl
      ++actor_rollout_ref.rollout.checkpoint_manager_class=recipe.remote_megatron_sglang.checkpoint_engine.ExternalSGLangCheckpointManager
      actor_rollout_ref.rollout.checkpoint_engine.custom_backend_module=recipe.remote_megatron_sglang.checkpoint_engine
      "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.external_sglang_nccl={sglang_endpoints: ['${SGLANG_ENDPOINT}']}"
    ) ;;
  mooncake)
    SYNC_ARGS+=(
      actor_rollout_ref.rollout.checkpoint_engine.backend=mooncake
      ++actor_rollout_ref.rollout.checkpoint_manager_class=verl.workers.rollout.external_sglang.checkpoint_manager.ExternalCheckpointManager
      "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.external_sglang={model_path: '${MODEL_PATH}', receivers: [{url: 'http://127.0.0.1:30000', resource: sglang_node, tp_size: ${SGLANG_TP:-1}}]}"
    ) ;;
  *) echo 'WEIGHT_SYNC must be nccl or mooncake' >&2; exit 2 ;;
esac

exec python -m recoverable_rl.agent_train \
  trainer.v1.trainer_mode=separate_async \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=false \
  actor_rollout_ref.hybrid_engine=false \
  "actor_rollout_ref.model.path=${MODEL_PATH}" \
  "data.train_files=${TRAIN_FILES}" "data.val_files=${VAL_FILES}" \
  "data.train_batch_size=${TRAIN_BATCH_SIZE:-2}" \
  "actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE:-2}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=megatron_sglang \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.data_parallel_size=1 \
  actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
  actor_rollout_ref.rollout.nnodes=1 \
  actor_rollout_ref.rollout.n_gpus_per_node=1 \
  "${SYNC_ARGS[@]}" "$@"
