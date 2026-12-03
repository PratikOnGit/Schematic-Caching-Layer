"""Phase 3 smoke test: cache policies, invalidation, tuner, feedback.

    docker compose exec -T app python scripts/verify_phase3.py

Uses the deterministic mock provider so results are stable. Checks:
  * TTL tiers and request-type classification surfaced in response headers
  * time-sensitive prompts bypass the cache (never cached, always fresh)
  * adaptive thresholds (creative needs ~0.98, classification tolerates ~0.88)
  * bulk invalidation by model turns a prior HIT back into a MISS
  * the threshold tuner returns a hit-rate/near-miss curve
  * feedback is recorded and aggregated with a suggestion
"""

from __future__ import annotations

import httpx

BASE = "http://localhost:8080"


def chat(user, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    r = httpx.post(
        f"{BASE}/v1/chat/completions",
        json={"model": "mock", "messages": messages, "temperature": 0.0},
        timeout=30,
    )
    h = r.headers
    return {
        "cache": h.get("X-Cache"),
        "sim": h.get("X-Cache-Similarity", "-"),
        "tier": h.get("X-Cache-TTL-Tier"),
        "type": h.get("X-Cache-Request-Type"),
        "threshold": h.get("X-Cache-Threshold"),
    }


def show(label, info):
    print(f"  {label:42} cache={info['cache']:6} tier={info['tier']:9} "
          f"type={info['type']:14} thr={info['threshold']}")


def main() -> int:
    print("=== Policy classification (TTL tier + adaptive threshold) ===")
    show("'What is Python?' (factual/stable)", chat("What is Python and how is it used?"))
    show("'...weather today?' (volatile)", chat("What is the weather today?"))
    show("'...latest AI news?' (volatile)", chat("What are the latest AI news headlines?"))
    show("'Write a poem...' (creative)", chat("Write a poem about the ocean"))
    show("'Classify sentiment...' (classification)", chat("Classify the sentiment: I love this product"))

    print("\n=== Time-sensitive bypass (never cached) ===")
    show("weather call 1", chat("What is the weather today?"))
    show("weather call 2 (still BYPASS)", chat("What is the weather today?"))

    print("\n=== Invalidation by model ===")
    show("seed 'Define a compiler'", chat("Define a compiler in one line"))
    show("repeat -> HIT", chat("Define a compiler in one line"))
    deleted = httpx.post(f"{BASE}/admin/invalidate", json={"by": "model", "value": "mock"}, timeout=30).json()
    print(f"  invalidate by model=mock -> {deleted}")
    show("after invalidation -> MISS", chat("Define a compiler in one line"))

    print("\n=== Threshold tuner ===")
    tuner = httpx.get(f"{BASE}/admin/tuner", timeout=30).json()
    print(f"  total_lookups={tuner['total_lookups']} with_neighbor={tuner['lookups_with_neighbor']} "
          f"default={tuner['current_default_threshold']}")
    for row in tuner["curve"]:
        print(f"    thr={row['threshold']:.2f}  hit_rate={row['hit_rate']:.3f}  "
              f"hits={row['hits']}  near_miss<=0.05={row['near_miss_within_0.05']}")

    print("\n=== Feedback loop ===")
    for good in (True, True, False):
        httpx.post(f"{BASE}/feedback", json={"request_type": "factual", "good": good}, timeout=30)
    stats = httpx.get(f"{BASE}/admin/feedback/stats", timeout=30).json()
    print(f"  {stats}")

    print("\n=== Overall stats ===")
    print(f"  {httpx.get(f'{BASE}/admin/stats', timeout=30).json()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
