#!/usr/bin/env python3
"""Probe the per-attempt gateway against an existing, idle external SGLang.

MODEL_PATH and SGLANG_URL must identify the same model. POLICY_VERSION labels
this isolated probe; this script does not coordinate training or weight updates.
"""

import asyncio
import os
import tempfile

import httpx
from recipe.remote_megatron_sglang.rollout_replica import ExternalSGLangProxyServer
from recoverable_rl.gateway import SessionGateway
from recoverable_rl.state import ArtifactStore
from transformers import AutoTokenizer


async def main():
    model, endpoint = os.environ["MODEL_PATH"], os.environ["SGLANG_URL"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    server = ExternalSGLangProxyServer(endpoint, response_length=24, max_model_len=4096)
    await server.set_global_steps(int(os.environ.get("POLICY_VERSION", "0")))
    with tempfile.TemporaryDirectory() as root:
        gateway = SessionGateway(
            "probe",
            ArtifactStore(root),
            tokenizer,
            server.generate,
            {"temperature": 0},
            prompt_length=4000,
            response_length=24,
        )
        url = await gateway.start("127.0.0.1")
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                response = await client.post(
                    url + "/chat/completions",
                    json={"model": model, "messages": [{"role": "user", "content": "The capital of France is?"}]},
                )
                response.raise_for_status()
                print(response.json()["choices"][0]["message"])
            turns = gateway.saved_turns(gateway.store, "probe")
            assert len(turns) == 1 and turns[0]["response_ids"]
            print({"turns": len(turns), "policy_version": turns[0]["max_global_steps"]})
        finally:
            await gateway.stop()


if __name__ == "__main__":
    asyncio.run(main())
