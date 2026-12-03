# Semantic Caching Layer for LLM APIs

**A drop-in caching proxy that cut LLM API latency by ~18x and served 89.8% of a
2,000-request workload without a model call — zero application code changes.**

Most LLM traffic is repetitive. Users ask the same things in different words
("What is Python?" and "Explain Python to me"), and support, search, and
assistant workloads repeat heavily. Every one of those calls is paid for and
waited on, even when the answer is already known. This service sits between an
application and any LLM provider, recognises when a new request is *semantically*
the same as one already answered, and serves the stored answer in milliseconds.

It is a proposal with code attached: here is what a cache like this would save if
deployed in front of our LLM calls, and here is the working system that proves it.

---

## Results

Measured on a local, fully free stack (local embeddings + a local Ollama model),
on a 2,000-request workload mixing unique, repeated, paraphrased, and
time-sensitive prompts.

### Hit rate

| Metric | Value |
|---|---|
| Hit rate (of cache-eligible requests) | **89.8%** |
| Time-sensitive prompts correctly bypassed | 217 / 2000 |
| Cache warming | 63% @ 200 reqs → 80% @ 800 → **89.8% @ 2000** |

The hit rate climbs as the cache warms, then plateaus — the expected shape for a
real workload.

### Latency (per request, cached vs uncached)

| Latency | P50 | P95 | P99 |
|---|---|---|---|
| **Cached (hit)** | 35 ms | 87 ms | 126 ms |
| **Uncached (miss)** | 645 ms | 736 ms | 793 ms |
| **Speedup** | ~18x | ~8x | ~6x |

Against a **real** model the gap is far larger: a `llama3.2:1b` generation of
**13,557 ms collapsed to 89 ms** when served from cache — about **150x**. The
mock provider used for the bulk load test simulates only 0.6 s of "generation",
so these numbers understate the win against a real paid API.

### Cost

Every hit is an API call that never happened. At an 89.8% hit rate, roughly 90%
of cacheable traffic is removed from the provider bill. Plugging a paid model's
pricing into the included cost model (configurable) turns that hit rate directly
into dollars saved; the service exports a live `cost_saved_usd` metric so the
savings accumulate on the dashboard in real time.

---

## How it works

```
  Application (OpenAI SDK, base_url -> this proxy)
        │  POST /v1/chat/completions
        ▼
  ┌───────────────────────────────────────────────┐
  │  FastAPI proxy                                 │
  │   1. split system prompt (exact) from the      │
  │      conversation (semantic)                   │
  │   2. embed the conversation (local MiniLM)     │
  │   3. nearest-neighbour search in Redis,        │
  │      scoped to the request's context           │
  │   4. similarity >= threshold ? HIT : MISS      │
  └───────────────────────────────────────────────┘
        │ HIT                         │ MISS
        ▼                             ▼
  stored response              provider (Ollama / mock / …)
  X-Cache: HIT                 generate -> store -> return
  ~35 ms                       X-Cache: MISS
        │
        ▼  /metrics
  Prometheus ──> Grafana dashboard (hit rate, cost, latency)
```

**Semantic, not exact.** Prompts are embedded with a local sentence-transformers
model; a cache hit is a cosine-similarity match above a tunable threshold, so
paraphrases hit the same entry.

**Safe isolation.** Two identical user prompts with different system prompts,
temperatures, models, or providers never share an entry — those fields form an
exact-match "context key", and semantic search happens only within a context.

**Policy-aware.** Each prompt is classified for:
- **Freshness (TTL tier):** factual/definitional prompts get a long TTL (24h);
  time-referencing prompts ("today", "latest", "weather") get a short TTL or
  bypass the cache entirely so answers are never stale.
- **Match strictness (adaptive threshold):** classification-style prompts tolerate
  looser matches (0.88); creative prompts require near-exact matches (0.98).

**Provider-agnostic.** Routing is by model name (Ollama today; the mock provider
for load tests; OpenAI/Anthropic are a one-rule addition). Streaming is supported:
misses stream from the provider while buffering, and only complete responses are
cached.

**Observable and tunable.** Every lookup is recorded, which powers a threshold
tuner (replay the real query distribution against candidate thresholds), a
near-miss analyser (queries that just missed — the best tuning opportunities),
and a feedback loop for data-driven threshold adjustment.

---

## Quick start

Prerequisites: Docker with Compose, Git, and at least 4 GB of available RAM.
On this project's dev machine Docker runs inside
WSL; the commands below are run from the project directory in WSL.

```bash
# 1. Bring up the whole stack (Redis, proxy, Ollama, Prometheus, Grafana)
docker compose up -d

# 2. Pull a small local model for real generations (one time)
docker compose exec ollama ollama pull llama3.2:1b

# 3. Send a request (OpenAI-compatible)
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2:1b","messages":[{"role":"user","content":"What is Python?"}]}' -i
#   -> first call: X-Cache: MISS   (real generation)
#   -> repeat:     X-Cache: HIT    (served from cache, ~tens of ms)

# 4. Run the load test that produced the numbers above
docker compose exec app python scripts/loadtest.py --n 2000 --concurrency 20 --flush
```

To point an existing app at the cache, change only the base URL to
`http://<host>:8080/v1`. No other code changes.

### Service URLs

| Service | URL | Purpose |
|---|---|---|
| Proxy API | http://localhost:8080 | OpenAI-compatible endpoint |
| Grafana | http://localhost:3001/d/semcache-overview | dashboards (anonymous viewing) |
| Prometheus | http://localhost:9090 | raw metrics |
| RedisInsight | http://localhost:8002 | browse cached entries |

---

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI-compatible chat completions (the proxy) |
| GET | `/health` | liveness |
| GET | `/metrics` | Prometheus metrics |
| POST | `/admin/invalidate` | bulk invalidate `{by: system_prompt\|system_hash\|model\|context_key\|provider\|all, value}` (use `system_prompt` with the raw text when a feature's prompt changes) |
| GET | `/admin/stats` | cache size and recent hit rate |
| GET | `/admin/tuner?thresholds=0.8,0.9,0.95` | hit-rate/near-miss curve per threshold |
| GET | `/admin/near-misses` | queries that landed just below threshold |
| POST | `/feedback` | record whether a served hit was acceptable |
| GET | `/admin/feedback/stats` | feedback aggregated per request type, with a tuning suggestion |

Responses carry `X-Cache: HIT|MISS|BYPASS`, and (when relevant)
`X-Cache-Similarity`, `X-Cache-TTL-Tier`, `X-Cache-Request-Type`,
`X-Cache-Threshold`.

---

## Configuration

All settings are environment variables with sensible defaults (prefix `CACHE_`).
See [.env.example](.env.example). The most useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | base cosine threshold for a hit |
| `CACHE_THRESHOLD_CLASSIFICATION` | `0.88` | looser threshold for classification prompts |
| `CACHE_THRESHOLD_CREATIVE` | `0.98` | stricter threshold for creative prompts |
| `CACHE_TTL_STABLE_SECONDS` | `86400` | TTL for factual/stable prompts |
| `CACHE_DEFAULT_TTL_SECONDS` | `21600` | default TTL tier |
| `CACHE_TTL_VOLATILE_SECONDS` | `3600` | TTL for time-sensitive prompts |
| `CACHE_COST_PER_1K_PROMPT_TOKENS` | `0.00015` | pricing for the cost-saved estimate |
| `CACHE_COST_PER_1K_COMPLETION_TOKENS` | `0.0006` | pricing for the cost-saved estimate |

> The default threshold is 0.90 rather than the often-quoted 0.95 because the free
> local MiniLM model scores paraphrases lower than OpenAI embeddings do. Use
> `/admin/tuner` to pick the right value for your traffic from real data.

---

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.12 | ecosystem |
| Proxy | FastAPI | drop-in OpenAI-compatible API |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | free, local, no API key |
| Vector store | Redis Stack + RedisVL | sub-millisecond vector search |
| Providers | Ollama (local) + mock; OpenAI/Anthropic pluggable | free local generation |
| Monitoring | Prometheus + Grafana | real-time hit-rate/cost dashboards |
| Orchestration | Docker Compose | one-command multi-service stack |

Everything in the default stack is free and runs locally; no paid API keys are
required to build, run, or benchmark it.

---

## Limitations and scaling

Honest notes, because they are the interesting engineering conversation:

- **Embedding throughput is the per-replica limit.** Every request is embedded,
  and for short prompts that step is CPU- and GIL-bound, so a single process
  tops out around ~16 req/s. Because all state lives in Redis, the proxy is
  stateless and scales **horizontally**: run N replicas behind a load balancer
  for N times the throughput. torch is pinned to one thread per embed so each
  replica parallelises cleanly across its cores.
- **Semantic matching trades recall for correctness.** A lower threshold lifts
  the hit rate but risks serving a loosely-related answer. The tuner, near-miss
  analyser, and feedback loop exist precisely to make that tradeoff with data,
  per request type, rather than by guessing.
- **Approximate answers.** A cache hit returns a *previous* answer. That is ideal
  for factual and classification traffic, handled carefully for creative traffic
  (very high threshold), and deliberately bypassed for time-sensitive prompts.

---

## Project layout

```
app/
  main.py          FastAPI proxy, streaming, admin/metrics endpoints
  cache.py         Redis vector index: lookup, store, invalidation, telemetry
  embeddings.py    local sentence-transformers embedder
  keys.py          context-key strategy (exact-match isolation)
  policies.py      TTL tiers + request-type classification + adaptive thresholds
  providers/       ollama, mock, routing
  metrics.py       Prometheus metrics and cost model
  models.py        OpenAI-compatible request/response schemas
monitoring/        Prometheus config + provisioned Grafana dashboard
scripts/           phase verification scripts and the load test
docker-compose.yml full stack
```
