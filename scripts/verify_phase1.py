"""Phase 1 smoke test: prove the similarity engine actually works.

Run it against a live Redis Stack instance (docker compose up -d redis):

    python scripts/verify_phase1.py

It stores one answer, then fires a batch of queries - the exact prompt, several
paraphrases that should hit, and unrelated prompts that should miss - and prints
the similarity and hit/miss decision for each. A different system prompt is also
tried to confirm the context_key correctly isolates cache entries.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a plain script without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cache import cache
from app.config import settings
from app.keys import build_context_key, system_prompt_hash


def make_context(system_prompt: str | None) -> tuple[str, str]:
    ctx = build_context_key(
        provider="ollama",
        model="llama3.2",
        system_prompt=system_prompt,
        temperature=0.0,
        top_p=1.0,
        max_tokens=256,
    )
    return ctx, system_prompt_hash(system_prompt)


def main() -> int:
    print(f"Connecting to Redis at {settings.redis_url} ...")
    cache.connect()
    print(f"Index '{settings.index_name}' ready. Threshold = {settings.similarity_threshold}\n")

    system_prompt = "You are a concise programming tutor."
    context_key, system_hash = make_context(system_prompt)

    seed_prompt = "What is Python?"
    seed_answer = '{"text": "Python is a high-level, general-purpose programming language."}'

    print(f"Seeding cache with: {seed_prompt!r}")
    key = cache.store(
        prompt=seed_prompt,
        response_json=seed_answer,
        context_key=context_key,
        system_hash=system_hash,
        model="llama3.2",
        provider="ollama",
    )
    print(f"Stored at {key}\n")

    probes = [
        ("What is Python?", "exact match -> expect HIT"),
        ("Explain Python to me", "paraphrase -> likely HIT"),
        ("Can you tell me what Python is?", "paraphrase -> likely HIT"),
        ("What is the capital of France?", "unrelated -> expect MISS"),
        ("How do I bake sourdough bread?", "unrelated -> expect MISS"),
    ]

    print("Lookups within the SAME context_key:")
    for probe, note in probes:
        result = cache.lookup(probe, context_key)
        sim = f"{result.similarity:.4f}" if result.similarity is not None else "  n/a "
        decision = "HIT " if result.hit else "MISS"
        print(f"  [{decision}] sim={sim}  {probe!r:45}  ({note})")

    print("\nSame user prompt, DIFFERENT system prompt (should isolate -> MISS):")
    other_ctx, _ = make_context("You are a sarcastic poet.")
    result = cache.lookup("What is Python?", other_ctx)
    if result.similarity is None:
        print("  [MISS] no entry under this context_key - isolation works")
    else:
        decision = "HIT " if result.hit else "MISS"
        print(f"  [{decision}] sim={result.similarity:.4f} - entry leaked across contexts!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
