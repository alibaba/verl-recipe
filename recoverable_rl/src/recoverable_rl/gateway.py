# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-attempt OpenAI gateway; raw behavior tokens are the only training source."""

import asyncio
import json
import math
import socket
import time
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from verl.utils.tokenizer import normalize_token_ids

from .state import ArtifactStore


def validate_turn(turn):
    prompt, tokens, probs = turn["prompt_ids"], turn["response_ids"], turn["logprobs"]
    if not prompt or not tokens or len(tokens) != len(probs):
        raise ValueError("Missing or misaligned behavior tokens/logprobs")
    if any(type(token) is not int or token < 0 for token in [*prompt, *tokens]):
        raise ValueError("Invalid token IDs")
    if any(not math.isfinite(prob) for prob in probs):
        raise ValueError("Non-finite behavior logprob")
    versions = [turn.get("min_global_steps"), turn.get("max_global_steps")]
    if any(type(version) is not int or version < 0 for version in versions) or versions[0] > versions[1]:
        raise ValueError("Behavior policy version is missing or invalid")


class SessionGateway:
    """One serial model stream per attempt, with durable recording before HTTP return."""

    def __init__(
        self,
        attempt_id,
        store: ArtifactStore,
        tokenizer,
        generate,
        sampling_params,
        *,
        prompt_length,
        response_length,
        tool_parser=None,
    ):
        self.attempt_id, self.store = attempt_id, store
        self.tokenizer, self.generate, self.tool_parser = tokenizer, generate, tool_parser
        self.sampling_params = dict(sampling_params)
        self.prompt_length, self.response_length = prompt_length, response_length
        self.lock = asyncio.Lock()
        self.turns = self.saved_turns(store, attempt_id)
        self.closed = False
        self.model_seconds = 0.0
        self.app = FastAPI()
        self.app.add_exception_handler(HTTPException, self.request_error)
        self.app.post(f"/{attempt_id}/v1/chat/completions")(self.complete)
        self.server = self.serve_task = self.socket = None

    async def request_error(self, request: Request, error: HTTPException):
        # Use OpenAI's error envelope so SDKs retain the actionable rejection
        # reason. Persist only the reason, never request bodies or credentials.
        await asyncio.to_thread(
            self.store.event,
            "gateway",
            "REJECTED",
            attempt_id=self.attempt_id,
            status=error.status_code,
            reason=str(error.detail),
        )
        return JSONResponse(
            {
                "error": {
                    "message": str(error.detail),
                    "type": "server_error" if error.status_code >= 500 else "invalid_request_error",
                    "code": None,
                }
            },
            status_code=error.status_code,
        )

    @staticmethod
    def saved_turns(store, attempt_id):
        turns = []
        while (turn := store.get(f"{attempt_id}/turn/{len(turns)}")) is not None:
            validate_turn(turn)
            turns.append(turn)
        return turns

    async def complete(self, request: Request):
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, "Request body must be an object")
        if self.closed or self.lock.locked():
            raise HTTPException(409, "Attempt closed or concurrent model call within one session")
        async with self.lock:
            if self.closed:
                raise HTTPException(409, "Attempt closed")
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise HTTPException(400, "messages must be a nonempty list")
            if any(not isinstance(message, dict) for message in messages):
                raise HTTPException(400, "Each message must be an object")
            messages = [dict(message) for message in messages]
            for message in messages:
                content = message.get("content", "")
                if isinstance(content, list):
                    # OpenAI clients can represent ordinary text as ordered
                    # content blocks (for example when adding cache metadata).
                    # Preserve every text block; never silently drop images or
                    # audio and then train on a different model input.
                    if any(
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                        for part in content
                    ):
                        raise HTTPException(400, "This recipe currently supports text and tool messages only")
                    message["content"] = "".join(part["text"] for part in content)
                elif not isinstance(content, (str, type(None))):
                    raise HTTPException(400, "This recipe currently supports text and tool messages only")
            if body.get("n", 1) != 1:
                raise HTTPException(400, "Use separate attempts for parallel choices")
            template = dict(add_generation_prompt=True, tokenize=True)
            if body.get("tools"):
                if self.tool_parser is None:
                    raise HTTPException(400, "Tool parser is required")
                template["tools"] = body["tools"]
            prompt = normalize_token_ids(self.tokenizer.apply_chat_template(messages, **template))
            if len(prompt) > self.prompt_length:
                raise HTTPException(400, "Agent context exceeds configured rollout.prompt_length")
            params = dict(self.sampling_params)
            params["logprobs"] = True
            # Do not inherit an SDK's hidden 2048 default or override training sampling policy.
            limit = body.get("max_completion_tokens", body.get("max_tokens", self.response_length))
            if type(limit) is not int or limit <= 0 or limit > self.response_length:
                raise HTTPException(400, "Output budget exceeds configured rollout.response_length")
            params["max_tokens"] = limit
            if body.get("stop") is not None:
                params["stop"] = body["stop"]
            request_id = uuid4().hex
            generate_started = time.monotonic()
            output = await self.generate(request_id=self.attempt_id, prompt_ids=prompt, sampling_params=params)
            generate_seconds = time.monotonic() - generate_started
            self.model_seconds += generate_seconds
            if output.stop_reason == "aborted":
                raise HTTPException(503, "Generation was interrupted; incomplete turns are not training data")
            extra = output.extra_fields
            version = extra.get("global_steps")
            turn = {
                "request_id": request_id,
                "prompt_ids": list(prompt),
                "response_ids": list(output.token_ids),
                "logprobs": list(output.log_probs or []),
                "min_global_steps": extra.get("min_global_steps", version),
                "max_global_steps": extra.get("max_global_steps", version),
                "generate_seconds": generate_seconds,
            }
            validate_turn(turn)
            text = self.tokenizer.decode(turn["response_ids"], skip_special_tokens=True)
            message, finish = {"role": "assistant", "content": text}, "stop"
            if self.tool_parser is not None:
                content, calls = await self.tool_parser.extract_tool_calls(turn["response_ids"])
                if calls:
                    for name in ("eos_token", "bos_token", "pad_token"):
                        boundary = getattr(self.tokenizer, name, None)
                        if boundary and content:
                            content = content.replace(boundary, "")
                    message = {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": [
                            {
                                "id": f"call_{uuid4().hex}",
                                "type": "function",
                                "function": {"name": call.name, "arguments": call.arguments},
                            }
                            for call in calls
                        ],
                    }
                    finish = "tool_calls"
            if output.stop_reason == "length":
                finish = "length"
            await asyncio.to_thread(self.store.put, f"{self.attempt_id}/turn/{len(self.turns)}", turn)
            self.turns.append(turn)
            response = {
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "policy"),
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": len(prompt),
                    "completion_tokens": len(output.token_ids),
                    "total_tokens": len(prompt) + len(output.token_ids),
                },
            }
            if body.get("stream"):
                # Valid SSE protocol, buffered until the complete token record is durable.
                async def events():
                    delta = dict(message)
                    if "tool_calls" in delta:
                        delta["tool_calls"] = [
                            {"index": index, **call} for index, call in enumerate(delta["tool_calls"])
                        ]
                    chunk = {
                        **response,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish}]
                    yield f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"

                return StreamingResponse(events(), media_type="text/event-stream")
            return response

    async def start(self, public_host: str):
        if not public_host or "/" in public_host:
            raise ValueError("A Sandbox-reachable Gateway host/IP is required")
        self.socket = socket.socket()
        self.socket.bind(("0.0.0.0", 0))
        self.socket.listen(128)
        port = self.socket.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(self.app, log_level="warning", access_log=False))
        self.serve_task = asyncio.create_task(self.server.serve(sockets=[self.socket]))
        try:
            async with asyncio.timeout(30):
                while not self.server.started:
                    if self.serve_task.done():
                        self.serve_task.result()
                        raise RuntimeError("Gateway exited before startup")
                    await asyncio.sleep(0.01)
        except BaseException:
            await self.stop()
            raise
        host = f"[{public_host}]" if ":" in public_host else public_host
        return f"http://{host}:{port}/{self.attempt_id}/v1"

    async def stop(self):
        self.closed = True
        if self.server:
            self.server.should_exit = True
        if self.serve_task:
            try:
                await asyncio.wait_for(self.serve_task, 30)
            finally:
                if self.socket:
                    self.socket.close()
