"""Mock provider.

Returns a deterministic answer with simulated "generation" latency. It needs no
external service, so it is ideal for exercising the proxy and for load tests that
measure cache behaviour (hit rate, latency savings) without spending time or
money on a real model. Use it by sending a model name that starts with "mock".
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

from ..models import ChatMessage, estimate_tokens
from .base import BaseProvider, ProviderResult, StreamChunk

# Simulated per-request latency, loosely imitating a small CPU model.
_SIMULATED_LATENCY_SECONDS = 0.6


def _answer(messages: list[ChatMessage]) -> str:
    last_user = next(
        (m.content for m in reversed(messages) if m.role == "user"),
        "",
    )
    return f"This is a mock answer to: {last_user.strip()[:200]}"


class MockProvider(BaseProvider):
    name = "mock"

    async def generate(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
    ) -> ProviderResult:
        await asyncio.sleep(_SIMULATED_LATENCY_SECONDS)
        content = _answer(messages)
        prompt_text = " ".join(m.content for m in messages)
        return ProviderResult(
            content=content,
            model=model,
            finish_reason="stop",
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens(content),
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
        content = _answer(messages)
        words = content.split(" ")
        # Spread the simulated latency across the streamed tokens.
        per_word = _SIMULATED_LATENCY_SECONDS / max(1, len(words))
        for word in words:
            await asyncio.sleep(per_word)
            yield StreamChunk(delta=word + " ")

        prompt_text = " ".join(m.content for m in messages)
        yield StreamChunk(
            done=True,
            finish_reason="stop",
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens(content),
        )
