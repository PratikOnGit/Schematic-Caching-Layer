# Demo guide

The one line to lead with:

> **A drop-in caching layer that cut LLM API P95 latency by ~8x and served 89.8%
> of a 2,000-request workload without a model call — zero application changes.**

Everything else is supporting evidence.

## Before recording

The stack must be up and warm so the numbers are representative:

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.2:1b        # one time
# Warm the model into memory so the first demo call reflects generation time,
# not a one-off model load:
docker compose exec app python -c "import httpx; httpx.post('http://localhost:8080/v1/chat/completions', json={'model':'llama3.2:1b','messages':[{'role':'user','content':'hi'}]}, timeout=180)"
```

Open the dashboard in a browser tab: http://localhost:3001/d/semcache-overview
(set the time range to Last 15 minutes, refresh 5s).

## The recording (about 90 seconds)

Two tabs side by side: a terminal and the Grafana dashboard.

1. **Run the narrated demo** in the terminal:
   ```bash
   docker compose exec app python scripts/demo.py
   ```
   It shows, in order:
   - a fresh question that the model actually generates (CACHE MISS, seconds)
   - the same question served from cache (CACHE HIT, tens of ms)
   - a **differently worded** question that still hits (semantic HIT, ~0.94 similarity)
   - a time-sensitive question that bypasses the cache (never stale)
   - the speedup and hit rate

2. **Point at the Grafana dashboard** while it updates: the hit-rate gauge, the
   cumulative "cost saved" stat climbing, and the latency panel showing cached
   requests far below uncached.

3. **Run the load test** to fill the dashboard with real traffic and the headline
   hit rate:
   ```bash
   docker compose exec app python scripts/loadtest.py --n 2000 --concurrency 20 --flush
   ```
   Narrate the hit-rate convergence as it climbs to ~90%.

## Talking points

- **Semantic, not string matching.** "What is Python?" and "Can you tell me what
  Python is?" hit the same entry at 0.94 cosine similarity. That is the whole idea.
- **Drop-in.** It mirrors the OpenAI chat-completions contract; switching an app
  to it is a base-URL change, nothing else.
- **Correctness guards.** Different system prompts, temperatures, or models never
  share an entry. Time-sensitive prompts bypass the cache. Creative prompts
  require near-exact matches.
- **The tradeoff is tunable with data.** `/admin/tuner` replays the real query
  distribution against candidate thresholds; `/admin/near-misses` surfaces the
  queries that just missed. This is how you choose recall vs accuracy instead of
  guessing.
- **Honest scaling story.** Embedding is the per-replica throughput limit; state
  lives in Redis, so the proxy is stateless and scales horizontally.

## Numbers to quote

| Claim | Value |
|---|---|
| Hit rate on a 2,000-request realistic workload | 89.8% |
| Cached latency (P50 / P95) | 35 ms / 87 ms |
| Uncached latency (P50 / P95) | 645 ms / 736 ms |
| Real model call vs cached hit (warm) | ~13,500 ms -> ~90 ms (~150x) |
| Semantic hit example | "Can you tell me what Python is?" -> 0.94 similarity |
