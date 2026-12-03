"""Realistic load test for the semantic cache proxy.

    docker compose exec -T app python scripts/loadtest.py --n 2000 --concurrency 20

Drives a realistic traffic mix through the proxy and reports the numbers that
make the portfolio headline:

  * hit rate (and how it converges as the cache warms)
  * latency percentiles, cached vs uncached (P50/P95/P99)
  * estimated cost saved, read from the service's own metrics

The workload imitates real usage: a pool of base questions sampled with a
skewed (Zipf-like) popularity so a few questions repeat a lot, a share of fresh
unique questions, light paraphrases of earlier questions (to exercise semantic
matching and the near-miss path), and a few time-sensitive prompts that bypass
the cache. We do not predict hits; we send traffic and measure what the server
actually decides.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import re
import statistics
import time

import httpx

APP = "http://localhost:8080"

TOPICS = [
    "Python", "Redis", "Docker", "Kubernetes", "TCP", "HTTP", "OAuth2", "JSON Web Tokens",
    "garbage collection", "B-trees", "consistent hashing", "the CAP theorem", "load balancing",
    "database indexing", "message queues", "gRPC", "GraphQL", "REST APIs", "caching strategies",
    "vector databases", "embeddings", "transformers", "backpropagation", "gradient descent",
    "SQL joins", "ACID transactions", "eventual consistency", "sharding", "rate limiting",
    "circuit breakers", "idempotency", "the TLS handshake", "DNS resolution", "CDNs",
    "container networking", "virtual memory", "mutexes", "deadlocks", "the actor model",
    "map-reduce", "bloom filters", "LRU caches", "write-ahead logs", "Raft consensus",
    "blue-green deployment", "feature flags", "observability", "distributed tracing", "SLOs",
]
FORMS = [
    "What is {}?",
    "Explain {} in simple terms.",
    "How does {} work?",
    "Give me a short overview of {}.",
    "What are the tradeoffs of {}?",
]


def build_pool() -> list[str]:
    return [form.format(topic) for topic in TOPICS for form in FORMS]


def paraphrase(prompt: str) -> str:
    variants = [
        f"Quick question: {prompt}",
        f"Please {prompt[0].lower() + prompt[1:]}",
        prompt.rstrip("?.") + ", briefly?",
        f"I'd like to understand {prompt[0].lower() + prompt[1:]}",
    ]
    return random.choice(variants)


TIME_SENSITIVE = [
    "What is the weather today?",
    "What are the latest news headlines right now?",
    "What is the current stock price of the market?",
]


def zipf_index(n: int) -> int:
    # Cheap skewed pick: square a uniform so low indices (popular) dominate.
    return min(n - 1, int(n * (random.random() ** 2)))


def build_workload(n: int, seed: int = 7) -> list[str]:
    random.seed(seed)
    pool = build_pool()
    random.shuffle(pool)
    sent: list[str] = []
    workload: list[str] = []
    for _ in range(n):
        r = random.random()
        if r < 0.10 and sent:
            workload.append(random.choice(TIME_SENSITIVE))          # time-sensitive -> bypass
        elif r < 0.50 or not sent:
            prompt = pool[zipf_index(len(pool))]                    # popularity-skewed pick
            workload.append(prompt)
            sent.append(prompt)
        else:
            base = sent[zipf_index(len(sent))]                      # repeat an earlier one
            workload.append(paraphrase(base) if random.random() < 0.25 else base)
    return workload


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    s = sorted(values)
    def pct(p):
        k = max(0, min(len(s) - 1, int(round(p / 100 * (len(s) - 1)))))
        return s[k]
    return {"p50": pct(50), "p95": pct(95), "p99": pct(99)}


def metric_value(text: str, name: str) -> float:
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            try:
                total += float(line.rsplit(" ", 1)[1])
            except (ValueError, IndexError):
                pass
    return total


async def worker(client, prompt, model, results):
    start = time.perf_counter()
    r = await client.post(
        f"{APP}/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0},
    )
    elapsed = time.perf_counter() - start
    results.append((r.headers.get("X-Cache", "?"), elapsed))


async def run(n: int, concurrency: int, model: str):
    workload = build_workload(n)
    results: list[tuple[str, float]] = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=120) as client:
        # Capture the cost-saved counter before the run so we report this run's delta.
        before = metric_value((await client.get(f"{APP}/metrics")).text, "semcache_cost_saved_usd_total")

        async def guarded(p):
            async with sem:
                await worker(client, p, model, results)

        wall_start = time.perf_counter()
        await asyncio.gather(*(guarded(p) for p in workload))
        wall = time.perf_counter() - wall_start

        metrics_text = (await client.get(f"{APP}/metrics")).text
        after = metric_value(metrics_text, "semcache_cost_saved_usd_total")
        tokens_saved = metric_value(metrics_text, "semcache_tokens_saved_total")

    return results, wall, after - before, tokens_saved


def report(results, wall, cost_delta, tokens_saved, n):
    hits = [e for e in results if e[0] == "HIT"]
    misses = [e for e in results if e[0] == "MISS"]
    bypass = [e for e in results if e[0] == "BYPASS"]
    eligible = len(hits) + len(misses)

    hit_lat = [e[1] * 1000 for e in hits]
    miss_lat = [e[1] * 1000 for e in misses]
    hp, mp = percentiles(hit_lat), percentiles(miss_lat)

    print("\n" + "=" * 62)
    print(f"LOAD TEST RESULTS  ({n} requests, {wall:.1f}s wall, {n / wall:.0f} req/s)")
    print("=" * 62)
    print(f"  Hits:   {len(hits):5}   Misses: {len(misses):5}   Bypass: {len(bypass):5}")
    print(f"  Hit rate (of cache-eligible): {len(hits) / eligible * 100:5.1f}%")
    print(f"\n  Latency (ms)        P50       P95       P99")
    print(f"    cached (hit)   {hp['p50'] or 0:8.1f}  {hp['p95'] or 0:8.1f}  {hp['p99'] or 0:8.1f}")
    print(f"    uncached(miss) {mp['p50'] or 0:8.1f}  {mp['p95'] or 0:8.1f}  {mp['p99'] or 0:8.1f}")
    if hp["p95"] and mp["p95"]:
        print(f"    -> P95 speedup on a hit: {mp['p95'] / hp['p95']:.0f}x faster")

    # Hit-rate convergence over the run (cache warming up).
    print("\n  Hit-rate convergence (cumulative, cache-eligible only):")
    step = max(1, n // 10)
    seen_h = seen_e = 0
    for i, (state, _) in enumerate(results, 1):
        if state in ("HIT", "MISS"):
            seen_e += 1
            seen_h += state == "HIT"
        if i % step == 0 or i == n:
            rate = seen_h / seen_e * 100 if seen_e else 0
            print(f"    after {i:5} reqs: {rate:5.1f}%")

    print(f"\n  Estimated cost saved this run: ${cost_delta:.4f}")
    print(f"  Tokens served from cache (cumulative): {int(tokens_saved)}")
    if len(hits):
        monthly = cost_delta / n * 1_000_000
        print(f"  Projected saving at 1M requests (same mix): ${monthly:,.2f}")
    print("=" * 62)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--model", default="mock")
    ap.add_argument("--flush", action="store_true", help="clear the cache before the run")
    args = ap.parse_args()

    if args.flush:
        httpx.post(f"{APP}/admin/invalidate", json={"by": "all"}, timeout=30)
        print("Cache flushed.")

    print(f"Running load test: n={args.n} concurrency={args.concurrency} model={args.model}")
    results, wall, cost_delta, tokens_saved = asyncio.run(run(args.n, args.concurrency, args.model))
    report(results, wall, cost_delta, tokens_saved, args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
