#!/usr/bin/env bash
# External Megatron + external SGLang, with durable RemoteAgent trajectories.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH}"
: "${TRAIN_FILES:?Set TRAIN_FILES to the prepared Harbor parquet}"
: "${VAL_FILES:?Set VAL_FILES to the prepared Harbor parquet}"
: "${RECOVERABLE_RL_RUN_ID:?Set a stable run ID}"
: "${RECOVERABLE_RL_STATE_DIR:?Set shared durable POSIX state storage}"
: "${HARBOR_SERVER_URL:?Set the Harbor Server URL}"
: "${REMOTE_AGENT_NAME:?Set the Server agent name}"

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MEGATRON_SGLANG_ENDPOINTS="${MEGATRON_SGLANG_ENDPOINTS:-http://sglang-rbg-leader:30000}"
export VERL_USE_EXTERNAL_MODULES="${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}recipe.remote_megatron_sglang.register,recoverable_rl.register_agent"

exec python -m recoverable_rl.agent_train \
  "hydra.searchpath=[pkg://verl.trainer.config,file://${RECIPE_DIR}/config]" \
  +remote_backend=megatron_sglang \
  +trainer.remote_backend=megatron_sglang \
  trainer.v1.trainer_mode=remote_megatron_sglang \
  "remote_backend.megatron_sglang.train_endpoint=${TRAIN_ENDPOINT:-http://megatron-train-master:8000}" \
  "remote_backend.megatron_sglang.sglang_endpoints=[${MEGATRON_SGLANG_ENDPOINTS}]" \
  "remote_backend.megatron_sglang.weight_sync.transport=${WEIGHT_SYNC_TRANSPORT:-nccl_http}" \
  actor_rollout_ref.rollout.name=megatron_sglang \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.data_parallel_size=1 \
  actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
  "actor_rollout_ref.model.path=${MODEL_PATH}" \
  "data.train_files=${TRAIN_FILES}" \
  "data.val_files=${VAL_FILES}" \
  "data.train_batch_size=${TRAIN_BATCH_SIZE:-2}" \
  "actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE:-2}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 \
  "$@"
