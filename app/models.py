"""Request/response schemas and helpers for the OpenAI-compatible proxy.

We accept the same body shape as OpenAI's /v1/chat/completions so any client can
switch to this proxy by changing only the base URL. Unknown fields are allowed
through (extra="allow") so provider-specific knobs do not break validation.
"""

from __future__ import annotations

import time
import uuid

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    user: str | None = None


def split_messages(messages: list[ChatMessage]) -> tuple[str | None, str]:
    """Separate the system prompt from the conversation.

    The system prompt determines behaviour and must match exactly for a cache
    entry to be reused, so it feeds the context key (not the embedding). The rest
    of the conversation (user/assistant turns) is what we match semantically, so
    we render it into a single stable string to embed and store.
    """
    system_parts: list[str] = []
    convo_parts: list[str] = []
    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)
        else:
            convo_parts.append(f"{message.role}: {message.content}")

    system_prompt = "\n".join(system_parts) if system_parts else None
    prompt_text = "\n".join(convo_parts).strip()
    return system_prompt, prompt_text


def estimate_tokens(text: str) -> int:
    """Very rough token estimate (~4 chars/token) used only when a provider does
    not report real token counts, e.g. the mock provider."""
    return max(1, len(text) // 4)


def build_completion_response(
    *,
    content: str,
    model: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict:
    """Assemble a non-streaming OpenAI chat.completion response envelope."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def build_stream_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: dict,
    finish_reason: str | None = None,
) -> dict:
    """Assemble one OpenAI chat.completion.chunk for server-sent events."""
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


def new_stream_context() -> tuple[str, int]:
    """A fresh (completion_id, created) pair shared across a stream's chunks."""
    return f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
