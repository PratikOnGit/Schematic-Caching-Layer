"""Prometheus metrics for the cache proxy.

We track the numbers that tell the cost/latency story: how often we hit, how much
faster hits are than misses, how much money the hits saved (priced against an
equivalent paid API), the live cache size, and the distribution of similarity
scores for hits vs misses (which is what the near-miss analysis and threshold
tuning read).
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .config import settings

REQUESTS = Counter(
    "semcache_requests_total",
    "Chat completion requests handled, by cache result.",
    ["result", "model", "request_type"],
)

LATENCY = Histogram(
    "semcache_request_latency_seconds",
    "End-to-end request latency, by cache result.",
    ["result", "model"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)

SIMILARITY = Histogram(
    "semcache_similarity_score",
    "Best-match similarity score seen on a lookup, by result.",
    ["result"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0),
)

TOKENS_SAVED = Counter(
    "semcache_tokens_saved_total",
    "Tokens that did not have to be generated because a hit was served.",
    ["model"],
)

COST_SAVED = Counter(
    "semcache_cost_saved_usd_total",
    "Estimated USD saved by serving hits, priced against a paid API.",
    ["model"],
)

CACHE_ENTRIES = Gauge(
    "semcache_cache_entries",
    "Current number of entries in the semantic cache.",
)


def _cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens / 1000.0 * settings.cost_per_1k_prompt_tokens
        + completion_tokens / 1000.0 * settings.cost_per_1k_completion_tokens
    )


def observe(
    *,
    result: str,            # "hit" | "miss" | "bypass"
    model: str,
    request_type: str,
    latency_seconds: float,
    similarity: float | None = None,
    saved_prompt_tokens: int = 0,
    saved_completion_tokens: int = 0,
) -> None:
    REQUESTS.labels(result=result, model=model, request_type=request_type).inc()
    LATENCY.labels(result=result, model=model).observe(latency_seconds)

    if similarity is not None:
        bucket = "hit" if result == "hit" else "miss"
        SIMILARITY.labels(result=bucket).observe(similarity)

    if result == "hit":
        TOKENS_SAVED.labels(model=model).inc(saved_prompt_tokens + saved_completion_tokens)
        COST_SAVED.labels(model=model).inc(_cost_usd(saved_prompt_tokens, saved_completion_tokens))


def render() -> tuple[bytes, str]:
    """Return (body, content_type) for the /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
