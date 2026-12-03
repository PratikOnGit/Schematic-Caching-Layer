"""Narrated end-to-end demo of the semantic cache.

    docker compose exec -T app python scripts/demo.py

Walks through the money shots, in order:
  1. a fresh question -> real model generation (slow MISS)
  2. the same question -> served from cache (instant HIT)
  3. a differently-worded question -> semantic HIT (no generation)
  4. a time-sensitive question -> cache bypass (always fresh)
  5. the resulting hit rate / savings

Uses the real local model (llama3.2:1b) so the latency difference is genuine.
"""

from __future__ import annotations

import time

import httpx

APP = "http://localhost:8080"
MODEL = "llama3.2:1b"


def ask(question: str) -> tuple[str, str, float, str]:
    start = time.perf_counter()
    r = httpx.post(
        f"{APP}/v1/chat/completions",
        json={"model": MODEL, "messages": [{"role": "user", "content": question}], "temperature": 0.0},
        timeout=180,
    )
    elapsed = time.perf_counter() - start
    cache = r.headers.get("X-Cache", "?")
    sim = r.headers.get("X-Cache-Similarity", "-")
    answer = r.json()["choices"][0]["message"]["content"].strip().replace("\n", " ")
    return cache, sim, elapsed, answer


def step(n: int, title: str, question: str):
    print(f"\n[{n}] {title}")
    print(f"    Q: {question!r}")
    cache, sim, elapsed, answer = ask(question)
    tag = {"HIT": "CACHE HIT", "MISS": "CACHE MISS", "BYPASS": "BYPASS"}.get(cache, cache)
    print(f"    -> {tag}  (similarity={sim})  in {elapsed*1000:,.0f} ms")
    print(f"    A: {answer[:110]}")
    return elapsed


def main() -> int:
    # Start from a clean slate so step 1 is a genuine miss.
    httpx.post(f"{APP}/admin/invalidate", json={"by": "all"}, timeout=30)
    print("=" * 64)
    print("  SEMANTIC CACHE LAYER - LIVE DEMO")
    print("=" * 64)

    t_miss = step(1, "Fresh question: the model actually generates this.",
                  "What is Python?")
    t_hit = step(2, "Exact same question: served from cache, no generation.",
                 "What is Python?")
    step(3, "Different wording, same meaning: semantic cache hit.",
         "Can you tell me what Python is?")
    step(4, "Time-sensitive question: bypassed so it is never stale.",
         "What is the weather today?")

    print("\n" + "-" * 64)
    if t_hit > 0:
        print(f"  Cache hit was ~{t_miss / t_hit:,.0f}x faster than the live model call")
        print(f"  ({t_miss*1000:,.0f} ms generated  ->  {t_hit*1000:,.0f} ms cached)")
    stats = httpx.get(f"{APP}/admin/stats", timeout=30).json()
    print(f"  Cache entries: {stats['cache_entries']}   Recent hit rate: {stats['hit_rate']*100:.0f}%")
    print("-" * 64)
    print("\n  Watch it accumulate live: http://localhost:3001/d/semcache-overview")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
