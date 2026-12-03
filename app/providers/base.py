"""Provider interface and the normalised shapes the proxy works with.

Each concrete provider translates our internal request into its own API and
returns results in these common shapes, so the proxy and cache never need to
know which backend produced an answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator

from ..models import ChatMessage


@dataclass
class ProviderResult:
    """A complete, non-streamed generation."""

    content: str
    model: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class StreamChunk:
    """One piece of a streamed generation.

    Intermediate chunks carry a text delta. The final chunk carries done=True
    plus the finish_reason and token counts, with an empty delta.
    """

    delta: str = ""
    done: bool = False
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BaseProvider:
    name: str = "base"

    async def generate(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
    ) -> ProviderResult:
        raise NotImplementedError

    async def stream(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
    ) -> AsyncIterator[StreamChunk]:
        raise NotImplementedError
        yield  # pragma: no cover  (makes this an async generator)
