"""Phase 2 smoke test: exercise the drop-in proxy over real HTTP.

Run it from inside the compose network (so it can reach the server):

    docker compose exec -T app python scripts/verify_phase2.py

It checks the OpenAI-compatible contract and the cache behaviour end to end:
  * X-Cache MISS on first sight of a prompt, HIT on a repeat
  * latency collapsing from "generation time" to near-zero on a hit
  * system-prompt isolation (same question, different system prompt -> MISS)
  * streaming (SSE) on both a miss and a hit
It runs once against the deterministic mock provider, then against the real
Ollama model to prove a genuine generated answer gets cached and reused.
"""

from __future__ import annotations

import json
import time

import httpx

BASE = "http://localhost:8080"


def call(model, user, system=None, stream=False, timeout=180.0):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    payload = {"model": model, "messages": messages, "temperature": 0.0, "stream": stream}

    start = time.perf_counter()
    if not stream:
        resp = httpx.post(f"{BASE}/v1/chat/completions", json=payload, timeout=timeout)
        elapsed = time.perf_counter() - start
        cache_state = resp.headers.get("X-Cache", "?")
        sim = resp.headers.get("X-Cache-Similarity", "-")
        content = resp.json()["choices"][0]["message"]["content"]
        return cache_state, sim, elapsed, content

    # Streaming: accumulate deltas from the SSE stream.
    content_parts = []
    with httpx.stream("POST", f"{BASE}/v1/chat/completions", json=payload, timeout=timeout) as resp:
        cache_state = resp.headers.get("X-Cache", "?")
        sim = resp.headers.get("X-Cache-Similarity", "-")
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0]["delta"]
            content_parts.append(delta.get("content", ""))
    elapsed = time.perf_counter() - start
    return cache_state, sim, elapsed, "".join(content_parts)


def row(label, result):
    state, sim, elapsed, content = result
    snippet = content.replace("\n", " ")[:60]
    print(f"  {label:36} [{state:4}] sim={sim:>6}  {elapsed*1000:8.1f} ms  {snippet!r}")


def main() -> int:
    print("=== Mock provider (deterministic, fast) ===")
    row("miss: 'What is Python?'", call("mock", "What is Python?"))
    row("hit:  'What is Python?' (repeat)", call("mock", "What is Python?"))
    row("near: 'Explain Python to me'", call("mock", "Explain Python to me"))
    row("isolate: diff system prompt", call("mock", "What is Python?", system="You are a pirate."))
    print("  -- streaming --")
    row("stream hit: 'What is Python?'", call("mock", "What is Python?", stream=True))
    row("stream miss: 'Define recursion'", call("mock", "Define recursion", stream=True))

    print("\n=== Ollama llama3.2:1b (real generation) ===")
    q = "In one sentence, what is the capital of France?"
    row("miss (real LLM call)", call("llama3.2:1b", q))
    row("hit  (served from cache)", call("llama3.2:1b", q))
    row("stream hit", call("llama3.2:1b", q, stream=True))

    print("\nDone. HIT rows should be dramatically faster than their MISS counterparts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
