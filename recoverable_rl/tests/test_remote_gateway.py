# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from types import SimpleNamespace

import httpx
import pytest

from recoverable_rl.gateway import SessionGateway
from recoverable_rl.remote import AmbiguousRun, InvalidRun, RemoteExecutor, verified_reward
from recoverable_rl.state import ArtifactStore


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [11, 12, 13]

    def decode(self, tokens, **kwargs):
        return "actual response"


def gateway(tmp_path, *, version=0, probs=None, stop_reason="completed"):
    calls = []

    async def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            token_ids=[31, 32],
            log_probs=probs if probs is not None else [-0.2, -0.3],
            stop_reason=stop_reason,
            extra_fields={"global_steps": version},
        )

    store = ArtifactStore(tmp_path)
    value = SessionGateway(
        "attempt", store, Tokenizer(), generate, {"temperature": 0.7}, prompt_length=100, response_length=4096
    )
    return value, calls, store


async def test_gateway_real_http_raw_tokens_version_zero_and_no_2048_cap(tmp_path):
    value, calls, store = gateway(tmp_path)
    base = await value.start("127.0.0.1")
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{base}/chat/completions",
                json={"model": "policy", "messages": [{"role": "user", "content": "question"}], "stream": True},
            )
        assert response.status_code == 200
        assert "[DONE]" in response.text
        assert calls[0]["prompt_ids"] == [11, 12, 13]
        assert calls[0]["sampling_params"]["max_tokens"] == 4096
        turn = store.get("attempt/turn/0")
        assert turn["response_ids"] == [31, 32]
        assert turn["logprobs"] == [-0.2, -0.3]
        assert turn["min_global_steps"] == turn["max_global_steps"] == 0
    finally:
        await value.stop()


@pytest.mark.parametrize("change", [{"version": None}, {"probs": [1.0]}, {"probs": [float("nan"), 0.0]}])
async def test_gateway_rejects_missing_version_and_corrupt_behavior(tmp_path, change):
    value, _, store = gateway(tmp_path, **change)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app), base_url="http://test") as client:
        with pytest.raises(ValueError):
            await client.post("/attempt/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
    assert store.get("attempt/turn/0") is None


async def test_aborted_generation_is_not_a_completed_training_turn(tmp_path):
    value, _, store = gateway(tmp_path, stop_reason="aborted")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app), base_url="http://test") as client:
        result = await client.post(
            "/attempt/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}
        )
    assert result.status_code == 503
    assert store.get("attempt/turn/0") is None


class ReconciledClient:
    def __init__(self):
        self.submits = self.queries = 0
        self.result = {"run_id": "server-run", "status": "completed", "rewards": {"reward": 0}}

    async def submit(self, *args):
        self.submits += 1
        raise AmbiguousRun("accepted, response lost")

    async def query(self, *args):
        self.queries += 1
        return self.result


async def test_unknown_post_is_queried_not_resubmitted_and_zero_reward_survives(tmp_path):
    client = ReconciledClient()
    store = ArtifactStore(tmp_path)
    result = await RemoteExecutor(store, client).execute("attempt", "/task", {})
    assert verified_reward(result) == 0.0
    assert await RemoteExecutor(store, client).execute("attempt", "/task", {}) == result
    assert (client.submits, client.queries) == (1, 1)


async def test_crash_after_submit_marker_never_posts_again(tmp_path):
    store, client = ArtifactStore(tmp_path), ReconciledClient()
    store.put("attempt/submitted", {"attempt_id": "attempt"})
    result = await RemoteExecutor(store, client).execute("attempt", "/task", {})
    assert result == client.result
    assert (client.submits, client.queries) == (0, 1)


async def test_concurrent_owner_cannot_start_a_second_remote_task(tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()

    class Client(ReconciledClient):
        async def submit(self, *args):
            self.submits += 1
            entered.set()
            await release.wait()
            return self.result

    from filelock import Timeout

    client = Client()
    executor = RemoteExecutor(ArtifactStore(tmp_path), client)
    first = asyncio.create_task(executor.execute("same", "/task", {}))
    await entered.wait()
    try:
        with pytest.raises(Timeout):
            await executor.execute("same", "/task", {})
    finally:
        release.set()
        await first
    assert client.submits == 1


@pytest.mark.parametrize(
    "result",
    [
        {"status": "error", "rewards": {"reward": 0}},
        {"status": "completed", "run_id": "id"},
        {"status": "completed", "run_id": "id", "rewards": {"reward": float("nan")}},
        {"status": "completed", "run_id": "id", "rewards": {"reward": 0}, "error": "environment failed"},
    ],
)
def test_infrastructure_errors_are_not_zero_rewards(result):
    with pytest.raises(InvalidRun):
        verified_reward(result)


async def test_request_rejection_preserves_its_reason_for_openai_clients(tmp_path):
    value, calls, store = gateway(tmp_path)
    from openai import AsyncOpenAI, BadRequestError

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app)) as http_client:
        async with AsyncOpenAI(
            base_url="http://test/attempt/v1", api_key="EMPTY", http_client=http_client, max_retries=0
        ) as client:
            with pytest.raises(BadRequestError, match="Output budget exceeds configured rollout.response_length"):
                await client.chat.completions.create(
                    model="policy", messages=[{"role": "user", "content": "x"}], max_tokens=4097
                )
    assert not calls
    assert store.get("attempt/turn/0") is None


async def test_openai_text_blocks_reach_the_tokenizer_in_order(tmp_path):
    from openai import AsyncOpenAI

    value, calls, store = gateway(tmp_path)
    seen = []

    class RecordingTokenizer(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            seen.extend(messages)
            return super().apply_chat_template(messages, **kwargs)

    value.tokenizer = RecordingTokenizer()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app)) as http_client:
        async with AsyncOpenAI(
            base_url="http://test/attempt/v1", api_key="EMPTY", http_client=http_client, max_retries=0
        ) as client:
            response = await client.chat.completions.create(
                model="policy",
                messages=[
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}],
                    },
                    {"role": "user", "content": "question"},
                ],
            )
    assert seen == [{"role": "system", "content": "firstsecond"}, {"role": "user", "content": "question"}]
    assert response.choices[0].message.content == "actual response"
    assert calls[0]["prompt_ids"] == store.get("attempt/turn/0")["prompt_ids"]


@pytest.mark.parametrize(
    "part", [{"type": "image_url", "image_url": {"url": "https://test/image"}}, {"type": "text", "text": 42}]
)
async def test_non_text_or_malformed_content_blocks_are_not_silently_dropped(tmp_path, part):
    value, calls, store = gateway(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app), base_url="http://test") as client:
        response = await client.post(
            "/attempt/v1/chat/completions",
            json={"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, part]}]},
        )
    assert response.status_code == 400
    assert not calls
    assert store.get("attempt/turn/0") is None


@pytest.mark.parametrize("prompt_limit", [2, 3])
async def test_transformers_mapping_output_is_normalized_before_budget_and_recording(tmp_path, prompt_limit):
    value, calls, store = gateway(tmp_path)

    class MappingTokenizer(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return SimpleNamespace(input_ids=[[11, 12, 13]], attention_mask=[[1, 1, 1]])

    value.tokenizer = MappingTokenizer()
    value.prompt_length = prompt_limit
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app), base_url="http://test") as client:
        response = await client.post(
            "/attempt/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}
        )
    if prompt_limit < 3:
        assert response.status_code == 400
        assert not calls
        assert store.get("attempt/turn/0") is None
    else:
        assert response.status_code == 200
        assert calls[0]["prompt_ids"] == [11, 12, 13]
        assert store.get("attempt/turn/0")["prompt_ids"] == [11, 12, 13]


async def test_openai_text_hides_boundary_tokens_without_changing_behavior(tmp_path):
    value, _, store = gateway(tmp_path)

    class BoundaryTokenizer(Tokenizer):
        def decode(self, tokens, **kwargs):
            return "command" if kwargs.get("skip_special_tokens") else "command<|im_end|>"

    value.tokenizer = BoundaryTokenizer()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=value.app), base_url="http://test") as client:
        response = await client.post(
            "/attempt/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}
        )
    assert response.json()["choices"][0]["message"]["content"] == "command"
    assert store.get("attempt/turn/0")["response_ids"] == [31, 32]
    assert store.get("attempt/turn/0")["logprobs"] == [-0.2, -0.3]
