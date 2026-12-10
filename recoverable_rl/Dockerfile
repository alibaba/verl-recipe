# syntax=docker/dockerfile:1.7
# Supply a digest-pinned image built from verl/docker/Dockerfile.uv.cu130.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG VERL_COMMIT
ARG RECIPE_COMMIT
ARG VERL_REPO=https://github.com/verl-project/verl
ARG RECIPE_REPO=https://github.com/alibaba/verl-recipe
ARG WITH_MODELEXPRESS=0
LABEL org.opencontainers.image.source="${RECIPE_REPO}" \
      io.verl.recoverable_rl.core.repository="${VERL_REPO}" \
      io.verl.recoverable_rl.recipe.repository="${RECIPE_REPO}" \
      io.verl.recoverable_rl.core.commit="${VERL_COMMIT}" \
      io.verl.recoverable_rl.recipe.commit="${RECIPE_COMMIT}" \
      io.verl.recoverable_rl.modelexpress="${WITH_MODELEXPRESS}"
ENV MX_DISABLE_PATCHES=1 UV_CACHE_DIR=/root/.cache/uv \
    PYTHONPATH="/workspace/verl:${PYTHONPATH}"

# Both source trees are clean archives locally, or separate authenticated CI checkouts.
# Dockerfile.dockerignore excludes their Git metadata and local secrets.
RUN python3 -m pip install --no-cache-dir --no-deps uv==0.12.9 && rm -rf /workspace/verl
COPY verl-src/ /workspace/verl/
COPY recipe/recoverable_rl/ /opt/recoverable_rl/
WORKDIR /workspace/verl
RUN --mount=type=cache,id=recoverable-rl-cu130,target=/root/.cache/uv \
    test "$(uname -m)" = x86_64 \
    && test -n "${VERL_COMMIT}" && test -n "${RECIPE_COMMIT}" \
    && uv sync --frozen --extra fsdp --extra vllm --no-dev \
    && /workspace/verl/.venv/bin/python /opt/recoverable_rl/scripts/check_frozen_image.py snapshot \
    && uv pip install --python /workspace/verl/.venv/bin/python \
         --require-hashes -r /opt/recoverable_rl/runtime-requirements.txt \
    && uv pip install --python /workspace/verl/.venv/bin/python --no-deps /opt/recoverable_rl \
    && case "${WITH_MODELEXPRESS}" in \
         0) ;; \
         1) uv pip install --python /workspace/verl/.venv/bin/python --no-deps \
              --require-hashes -r /opt/recoverable_rl/modelexpress-requirements.txt \
            && /workspace/verl/.venv/bin/python -c \
              'from recoverable_rl.model_loading import check_model_loading_dependencies; print(check_model_loading_dependencies()); from modelexpress.engines.vllm.loader import MxModelLoader' ;; \
         *) exit 2 ;; \
       esac \
    && /workspace/verl/.venv/bin/python /opt/recoverable_rl/scripts/check_frozen_image.py verify \
    && VERL_USE_EXTERNAL_MODULES=recoverable_rl.register /workspace/verl/.venv/bin/python \
         -c 'from recoverable_rl.train import RecoverableTaskRunner; import recoverable_rl.rollout; import recoverable_rl.register' \
    && /workspace/verl/.venv/bin/python -m recoverable_rl.smoke \
    && uv pip freeze --python /workspace/verl/.venv/bin/python > /opt/recoverable-rl-freeze.txt
ENV VIRTUAL_ENV=/workspace/verl/.venv \
    PATH="/workspace/verl/.venv/bin:${PATH}" \
    VERL_USE_EXTERNAL_MODULES=recoverable_rl.register_agent \
    RECOVERABLE_RL_CORE_REVISION=${VERL_COMMIT}
CMD ["recoverable-rl", "--help"]
