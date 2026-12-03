# Interview prep: Semantic Caching Layer for LLM APIs

Questions an interviewer is likely to ask, with answers grounded in what this
project actually does. Organised from "explain it" to "defend it" to "scale it"
to "what went wrong". Every answer maps to real code and real measured numbers.

---

## 1. The 30-second pitch

**Q: What did you build?**
A drop-in caching proxy that sits between an application and any LLM provider. It
embeds each incoming prompt, finds semantically similar prompts already answered,
and serves the stored response in milliseconds instead of paying for and waiting
on another model call. It is OpenAI-API-compatible, so adopting it is a base-URL
change with no other code changes. On a 2,000-request realistic workload it hit
an 89.8% hit rate and cut per-request latency from ~645 ms (P50) to ~35 ms.

**Q: Why does this matter / what's the business case?**
LLM traffic is repetitive and every call costs money and latency. At an ~90% hit
rate, roughly 90% of cacheable calls never reach the provider, which is a direct
cut to the API bill and a large latency win for users. The service exports a live
"cost saved" metric so the savings are visible on a dashboard.

---

## 2. How it works (architecture)

**Q: Walk me through a request.**
1. The proxy splits the messages into the system prompt (exact-match identity)
   and the conversation (semantic identity).
2. It builds a *context key* = hash(provider, model, system-prompt hash,
   temperature, top_p, max_tokens).
3. It embeds the conversation with a local sentence-transformers model.
4. It does a nearest-neighbour vector search in Redis, **filtered to that context
   key**, and takes the top match.
5. If cosine similarity >= threshold, it is a HIT: return the stored answer with
   `X-Cache: HIT`. Otherwise MISS: call the provider, store the response with its
   embedding and metadata, return with `X-Cache: MISS`.

**Q: What are the components?**
FastAPI proxy, Redis Stack (vector store via RedisVL), a local embedding model,
pluggable providers (Ollama + a mock; OpenAI/Anthropic are a routing rule away),
Prometheus for metrics, Grafana for dashboards. All orchestrated with Docker
Compose.

**Q: Why a proxy instead of a library?**
A proxy is language-agnostic and drop-in: any client that speaks the OpenAI API
can use it with zero code change, and the cache is shared across all of them.

---

## 3. Semantic matching

**Q: Why not just hash the prompt string?**
Exact string matching misses the most common real-world case: the same intent
worded differently. "What is Python?" and "Can you tell me what Python is?" should
share an answer. We proved that pair hits at 0.94 cosine similarity.

**Q: How does the similarity search work?**
Prompts are embedded into 384-dimensional vectors (all-MiniLM-L6-v2),
L2-normalised so cosine similarity is a dot product. Redis does a KNN search with
the COSINE metric and returns a distance; similarity = 1 - distance. A hit is
similarity >= a configurable threshold.

**Q: Why that embedding model?**
all-MiniLM-L6-v2 is small, fast on CPU, free, and needs no API key, which fits
the "build it free" constraint. The tradeoff: it scores paraphrases a bit lower
than OpenAI's embeddings, so I calibrated the default threshold down to 0.90 and
built a tuner to set it from data. Swapping in OpenAI embeddings is a one-file
change.

**Q: FLAT vs HNSW index?**
I used a FLAT (brute-force exact) index. At this scale it is sub-millisecond and
exact, with no recall loss. For millions of entries I would switch to HNSW for
sub-linear search, accepting approximate recall; the schema change is localized to
the index definition.

---

## 4. Cache key and isolation

**Q: How do you avoid serving the wrong cached answer?**
Semantic similarity alone is unsafe: the same question under a different system
prompt, temperature, or model is a different request. I split identity into an
exact-match context key (provider, model, system-prompt hash, temperature, top_p,
max_tokens) and the fuzzy embedding. Vector search only happens **within** a
context key, so entries never cross-contaminate between use cases.

**Q: Why hash the system prompt into the key instead of embedding it?**
The system prompt defines behaviour and must match exactly; a near-miss there
would change the answer's character. So it is exact-match (hashed), while the user
conversation is the part we match semantically.

---

## 5. Cache policies

**Q: How do you handle time-sensitive questions like "what's the weather today"?**
A keyword classifier assigns a TTL tier per prompt. Factual/definitional prompts
get a long TTL (24h); prompts referencing the present ("today", "latest", "news")
get a short TTL (1h); the most volatile ("weather", "stock price", "right now")
bypass the cache entirely and always generate fresh. The decision is surfaced in
the `X-Cache-TTL-Tier` header.

**Q: What are adaptive thresholds?**
Different request types tolerate different match looseness. Classification tasks
have a small answer space, so they can match at 0.88; creative tasks must match
near-exactly (0.98) or you would serve a stale "creative" answer to a new prompt.
The classifier picks the threshold per request.

**Q: Isn't caching creative/high-temperature output wrong?**
Good catch and a real limitation. Temperature is in the context key, so different
temperatures never collide, but two identical high-temperature requests will get
the same cached answer, which removes the variation the user may expect. Today I
mitigate with a very high threshold for creative prompts; the cleaner fix is to
skip caching above a temperature threshold, which is a small policy addition.

---

## 6. Invalidation

**Q: A feature's system prompt changed. Do you serve stale answers?**
No, for free: because the system prompt hash is in the context key, new requests
compute a different key and cannot match old entries, so they regenerate. Old
entries simply expire on TTL. If you want them gone immediately, there is a
one-call purge: `POST /admin/invalidate {by:"system_prompt", value:"<text>"}`,
which hashes the text and deletes matching entries. I verified that purging prompt
A's entries leaves prompt B's intact.

**Q: Model upgrade (e.g. a new GPT version)?**
`invalidate {by:"model", value:"<model>"}` drops all entries for that model, since
the model is a tag on every entry. There is also `by:"all"` and by context key or
provider.

---

## 7. Streaming

**Q: How do you cache a streamed response?**
On a miss I stream chunks from the provider to the client while buffering the full
text, and only write to the cache after a clean completion — so partial or failed
streams are never cached. On a hit there is nothing to stream from upstream, so I
emit the stored answer immediately as a single SSE chunk. The client sees standard
OpenAI `chat.completion.chunk` events either way.

---

## 8. Monitoring

**Q: What do you measure?**
Prometheus metrics: requests by result (hit/miss/bypass) and model, latency
histograms per result, similarity-score distribution for hits vs misses, cache
size, tokens saved, and estimated USD saved (priced against a configurable paid
API). Grafana shows hit rate, cumulative cost saved, latency percentiles cached vs
uncached, and requests/sec. The dashboard is provisioned in code so it appears on
first boot.

**Q: What is the near-miss analyser for?**
Every lookup's best-match similarity is logged. The near-miss endpoint surfaces
misses that landed just below the threshold — the highest-value, lowest-risk
candidates to recover by nudging the threshold down, and a signal that a
query-normalisation step (stripping filler words) might help.

**Q: What is the threshold tuner?**
It replays the recorded query distribution against candidate thresholds and
reports the hit-rate/near-miss curve for each. That turns "pick a threshold" from
a guess into a data-driven decision — and it is the core demonstration of the
recall-vs-accuracy tradeoff.

---

## 9. Performance and the load test

**Q: What were the headline numbers?**
89.8% hit rate on 2,000 mixed requests, warming 63% -> 80% -> 90%. Clean
per-request latency: cached P50/P95 = 35/87 ms vs uncached 645/736 ms (~8-18x).
Against a real model, a 13.5s llama3.2:1b generation collapsed to ~90 ms cached
(~150x).

**Q: Your throughput was ~16 req/s. Why, and is that a problem?**
Every request must be embedded, and for short prompts that step is CPU- and
GIL-bound in a single Python process, which caps one replica around 16 req/s. It
is not a correctness problem and it scales out cleanly: all state lives in Redis,
so the proxy is stateless and you run N replicas behind a load balancer for N
times the throughput. I pinned torch to one thread per embed so each replica
parallelises across its cores instead of oversubscribing them.

**Q: How would you push single-node throughput higher?**
Batch embeddings across concurrent requests, run multiple uvicorn workers (with
Prometheus multiprocess mode), use a faster/quantised embedding model or an ONNX
runtime, or move embedding to a GPU. Each is a measured tradeoff against
complexity and memory.

---

## 10. Challenges I hit (be ready for "tell me about a hard bug")

**Q: What was the hardest part?**
Three real ones:
1. **Concurrency bottleneck.** The first 2,000-request run showed cache hits
   taking ~1s — almost as slow as misses. The embedding call was running
   synchronously on the async event loop, serialising all requests. I moved it to
   a thread pool, then discovered it was GIL-bound and pinned torch to one thread;
   the honest conclusion was that this scales horizontally, not vertically, which
   I documented.
2. **Threshold calibration.** The spec suggested starting at 0.95, but the free
   local model scored real paraphrases at 0.82-0.94, so 0.95 missed almost
   everything. I lowered the default to 0.90 and built the tuner so the choice is
   data-driven rather than a magic number.
3. **Environment.** Docker ran inside WSL (no Docker Desktop), a native Windows
   Redis already held port 6379, WSL idled and stopped containers, and a
   numpy/Python-version conflict broke the image build. I solved these by running
   everything in the compose network with restart policies, publishing Redis on
   6380, and building on Python 3.12.

**Q: How did you validate each phase?**
Each phase has a verification script (`scripts/verify_phase1..4`,
`verify_system_prompt_change`, plus the load test and demo) that exercises it
end-to-end and prints observable results, so correctness is demonstrated, not
assumed.

---

## 11. Correctness, edge cases, failure modes

**Q: What happens if Redis is down?**
Lookups and stores are best-effort around the request: a provider call still
succeeds, telemetry writes are swallowed, and the index connects lazily. A hard
Redis outage degrades to pass-through (every request is a miss) rather than an
outage of the proxy itself. Hardening this with explicit circuit-breaking is a
listed improvement.

**Q: If the provider errors mid-stream?**
The store only runs after a clean completion, so a failed stream caches nothing
and the client receives an error event. Non-streaming provider errors return a 502
with a structured error body.

**Q: Could two concurrent identical misses both call the provider?**
Yes — there is a brief window where two identical cold requests both miss and both
generate (a cache stampede). A single-flight lock per context+embedding bucket
would collapse them; I called this out as future work rather than pretending it is
solved.

**Q: Privacy/security concerns?**
Prompts and responses are stored in Redis, so in production you would treat the
cache as sensitive: auth on the proxy, TLS to Redis, encryption at rest, per-tenant
isolation (the context key could include a tenant id), and TTLs that respect data
retention policy. The cache can also leak one user's answer to another if they
share a context key, which is correct for shared knowledge but must be scoped by
tenant for private data.

---

## 12. Scaling and production readiness

**Q: How does this scale to production traffic?**
Horizontally. The proxy is stateless; Redis is the shared state. Add replicas
behind a load balancer for throughput, run Redis in cluster/HA mode for capacity
and availability, and cap memory with TTLs plus Redis eviction. Embedding can be
split into its own service or batched. Metrics and dashboards already exist for
capacity planning.

**Q: How do you bound memory / evict?**
Every entry has a TTL (tiered by content), so the cache self-trims. On top of that
Redis maxmemory with an LRU/LFU policy caps total size and evicts cold entries.

**Q: Multi-tenant?**
Add a tenant identifier to the context key so tenants never share entries, and tag
entries with it for per-tenant invalidation and metrics.

---

## 13. Design tradeoffs (be ready to defend any choice)

| Decision | Why | Tradeoff / alternative |
|---|---|---|
| Local MiniLM embeddings | free, private, no key | lower paraphrase similarity than OpenAI; tunable |
| FLAT vector index | exact, simple, sub-ms at this scale | HNSW needed for millions of entries |
| Redis Stack | sub-ms vector search + TTL in one store | Qdrant/pgvector are alternatives |
| Threshold 0.90 default | calibrated to MiniLM on real paraphrases | per-traffic tuning via /admin/tuner |
| Embed the conversation, hash the system prompt | behaviour must match exactly, intent fuzzily | could embed system prompt too for looser reuse |
| Cache after full completion only | never cache partial/failed output | adds no latency; correct-by-construction |
| Proxy, not SDK | language-agnostic, shared cache | one more network hop |

---

## 14. "What would you do differently / improve?"

- Single-flight locking to prevent cache stampedes on cold popular prompts.
- Query normalisation (lowercase, strip filler) before embedding to lift recall,
  informed by the near-miss analyser.
- Skip caching above a temperature threshold for genuinely non-deterministic
  creative output.
- Multi-worker/multiprocess metrics and batched embeddings for single-node
  throughput.
- A real labelled evaluation set to measure "wrong answer" rate at each threshold,
  closing the loop the feedback endpoint opens.

---

## 15. Rapid-fire concepts

- **Cosine similarity**: angle between two vectors; 1 = identical direction. With
  normalised vectors it equals the dot product.
- **Why normalise embeddings?** So cosine reduces to a dot product and distances
  are comparable; it is what the Redis COSINE metric expects.
- **Embedding**: a dense vector capturing semantic meaning; similar meanings land
  close together.
- **TTL**: per-key expiry in Redis; here it is tiered by how time-sensitive the
  content is.
- **P50/P95/P99**: median and tail latencies; tails matter because they are the
  worst user experiences.
- **Idempotency of a hit**: a hit returns a prior answer, so it is only safe where
  a repeated answer is acceptable — hence the policy layer.

---

## 16. One-liners to land

- "It is a semantic cache, not a string cache — paraphrases hit."
- "Correctness first: different system prompts, models, or temperatures never
  share an entry."
- "The threshold is the whole game, so I made it tunable with real data instead of
  a magic number."
- "State lives in Redis, so the proxy scales horizontally."
- "I measured everything, including the number I'm not proud of — single-node
  throughput — and explained how to fix it."
