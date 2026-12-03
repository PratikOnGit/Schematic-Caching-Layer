"""Cache key strategy.

Semantic similarity alone is not enough to decide whether two requests may share
a cached answer. "What is Python?" asked with a terse-expert system prompt and
temperature 0 is a different request from the same question asked with a
chatty-tutor system prompt and temperature 1, even though the user text is
identical.

So we split the identity of a request into two parts:

  * context_key - a hash of everything that must match exactly: provider, model,
    system prompt, and the generation parameters that change the output
    (temperature, top_p, max_tokens). Semantic lookups are scoped to a single
    context_key, which prevents cross-contamination between use cases.

  * the prompt embedding - the fuzzy part, matched by cosine similarity within a
    context_key.

system_hash is also exposed on its own so cache entries can be invalidated when a
feature's system prompt changes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _stable_hash(payload: Any) -> str:
    """Deterministic short hash of an arbitrary JSON-serialisable payload."""
    serialised = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialised.encode("utf-8")).hexdigest()[:16]


def system_prompt_hash(system_prompt: str | None) -> str:
    """Hash of the system prompt, used both in the context key and for targeted
    invalidation when a feature's system prompt changes."""
    return _stable_hash({"system": system_prompt or ""})


def build_context_key(
    *,
    provider: str,
    model: str,
    system_prompt: str | None,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int | None,
) -> str:
    """Build the exact-match context key for a request.

    Parameters that do not alter the generated text (user id, request id, stream
    flag) are deliberately excluded so they do not fragment the cache.
    """
    components = {
        "provider": provider,
        "model": model,
        "system_hash": system_prompt_hash(system_prompt),
        # Round floats so 0.7 and 0.70000001 collapse to the same bucket.
        "temperature": round(temperature, 3) if temperature is not None else None,
        "top_p": round(top_p, 3) if top_p is not None else None,
        "max_tokens": max_tokens,
    }
    return _stable_hash(components)
