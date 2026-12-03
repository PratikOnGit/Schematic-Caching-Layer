"""Ollama provider.

Talks to Ollama's native /api/chat endpoint (rather than its OpenAI-compatible
shim) because the native response reports token counts and a done_reason, which
we want for cost/latency accounting and for storing accurate usage in the cache.
"""

from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from ..config import settings
from ..models import ChatMessage
from .base import BaseProvider, ProviderResult, StreamChunk


def _finish_reason(done_reason: str | None) -> str:
    # Ollama uses "stop" normally and "length" when it hits num_predict.
    if done_reason in ("length", "limit"):
        return "length"
    return "stop"


def _options(temperature: float | None, top_p: float | None, max_tokens: int | None) -> dict:
    options: dict = {}
    if temperature is not None:
        options["temperature"] = temperature
    if top_p is not None:
        options["top_p"] = top_p
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    return options


class OllamaProvider(BaseProvider):
    name = "ollama"

    def __init__(self, base_url: str | None = None) -> None:
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")

    def _payload(self, model, messages, temperature, top_p, max_tokens, stream):
        return {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "options": _options(temperature, top_p, max_tokens),
        }

    async def generate(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
    ) -> ProviderResult:
        payload = self._payload(model, messages, temperature, top_p, max_tokens, stream=False)
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            resp = await client.post(f"{self._base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        return ProviderResult(
            content=data.get("message", {}).get("content", ""),
            model=model,
            finish_reason=_finish_reason(data.get("done_reason")),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
        )

    async def stream(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
    ) -> AsyncIterator[StreamChunk]:
        payload = self._payload(model, messages, temperature, top_p, max_tokens, stream=True)
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            async with client.stream("POST", f"{self._base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("done"):
                        yield StreamChunk(
                            done=True,
                            finish_reason=_finish_reason(data.get("done_reason")),
                            prompt_tokens=int(data.get("prompt_eval_count", 0)),
                            completion_tokens=int(data.get("eval_count", 0)),
                        )
                    else:
                        delta = data.get("message", {}).get("content", "")
                        if delta:
                            yield StreamChunk(delta=delta)
