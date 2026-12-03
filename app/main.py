"""The drop-in proxy API.

Mirrors OpenAI's POST /v1/chat/completions so an application can switch to this
service by changing only the base URL. Every response carries an X-Cache header
(HIT or MISS); hits also carry X-Cache-Similarity so callers can see how close
the match was.

Flow per request:
  1. Split system prompt (exact-match, into the context key) from the
     conversation (semantic-match, embedded).
  2. Look up the nearest cached entry within that context key.
  3. On a hit, rebuild and return the stored answer instantly.
  4. On a miss, call the routed provider, return the answer, and store it
     (reusing the embedding computed during lookup).
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from . import metrics
from .cache import LookupResult, cache
from .embeddings import embedder
from .keys import build_context_key, system_prompt_hash
from .models import (
    ChatCompletionRequest,
    build_completion_response,
    build_stream_chunk,
    new_stream_context,
    split_messages,
)
from .policies import classify
from .providers import get_provider


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Connect (and create the index if needed) once at startup.
    cache.connect()
    # Warm up the embedding model now so the first real request does not pay the
    # one-time model-load cost (tens of seconds on CPU) and latency stays honest.
    from .embeddings import embedder

    embedder.embed("warmup")
    yield


app = FastAPI(title="Semantic Cache Proxy", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


def _normalised_record(result) -> str:
    """Serialise a provider result into the compact shape we cache."""
    return json.dumps(
        {
            "content": result.content,
            "model": result.model,
            "finish_reason": result.finish_reason,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }
    )


def _response_from_cache(entry: dict) -> dict:
    cached = json.loads(entry["response"])
    return build_completion_response(
        content=cached["content"],
        model=cached["model"],
        finish_reason=cached.get("finish_reason", "stop"),
        prompt_tokens=int(cached.get("prompt_tokens", 0)),
        completion_tokens=int(cached.get("completion_tokens", 0)),
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    start = time.perf_counter()
    body = await request.json()
    req = ChatCompletionRequest(**body)

    provider = get_provider(req.model)
    system_prompt, prompt_text = split_messages(req.messages)
    context_key = build_context_key(
        provider=provider.name,
        model=req.model,
        system_prompt=system_prompt,
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
    )
    system_hash = system_prompt_hash(system_prompt)

    # Policy decides the per-request threshold (adaptive), the TTL tier, and
    # whether this prompt may touch the cache at all (time-sensitive bypass).
    decision = classify(prompt_text)
    policy_headers = {
        "X-Cache-TTL-Tier": decision.ttl_tier,
        "X-Cache-Request-Type": decision.request_type,
        "X-Cache-Threshold": f"{decision.threshold:.2f}",
    }

    if decision.cache_enabled:
        # Embedding is CPU-bound; run it off the event loop so concurrent
        # requests are not serialised behind each other's embedding step.
        embedding = await asyncio.to_thread(embedder.embed, prompt_text)
        lookup = cache.lookup(
            prompt_text, context_key, embedding=embedding, threshold=decision.threshold
        )
    else:
        # Volatile prompt: skip the cache so the answer is always fresh.
        lookup = LookupResult(hit=False, similarity=None, entry=None, redis_key=None, embedding=None)

    cache.record_lookup(
        similarity=lookup.similarity,
        hit=lookup.hit,
        request_type=decision.request_type,
        threshold=decision.threshold,
        ttl_tier=decision.ttl_tier,
    )

    # ----- cache HIT -----------------------------------------------------
    if lookup.hit:
        cached = json.loads(lookup.entry["response"])
        metrics.observe(
            result="hit",
            model=req.model,
            request_type=decision.request_type,
            latency_seconds=time.perf_counter() - start,
            similarity=lookup.similarity,
            saved_prompt_tokens=int(cached.get("prompt_tokens", 0)),
            saved_completion_tokens=int(cached.get("completion_tokens", 0)),
        )
        headers = {
            "X-Cache": "HIT",
            "X-Cache-Similarity": f"{lookup.similarity:.4f}",
            **policy_headers,
        }
        if req.stream:
            return StreamingResponse(
                _stream_from_cache(lookup.entry, req.model),
                media_type="text/event-stream",
                headers=headers,
            )
        return JSONResponse(_response_from_cache(lookup.entry), headers=headers)

    # ----- cache MISS (or bypass) ----------------------------------------
    result_label = "miss" if decision.cache_enabled else "bypass"
    miss_headers = {"X-Cache": "MISS" if decision.cache_enabled else "BYPASS", **policy_headers}
    if lookup.similarity is not None:
        # Nearest neighbour existed but fell below threshold: a near-miss.
        miss_headers["X-Cache-Similarity"] = f"{lookup.similarity:.4f}"

    # ttl_seconds=0 (no_cache tier) makes cache.store a no-op, so a bypass never
    # writes anything.
    store_kwargs = dict(
        context_key=context_key,
        system_hash=system_hash,
        model=req.model,
        provider=provider.name,
        embedding=lookup.embedding,
        ttl_seconds=decision.ttl_seconds,
    )

    if req.stream:
        return StreamingResponse(
            _stream_from_provider(
                req, provider, prompt_text, store_kwargs,
                start=start, result_label=result_label,
                request_type=decision.request_type, similarity=lookup.similarity,
            ),
            media_type="text/event-stream",
            headers=miss_headers,
        )

    try:
        result = await provider.generate(
            model=req.model,
            messages=req.messages,
            temperature=req.temperature,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
        )
    except httpx.HTTPError as exc:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"Upstream provider error: {exc}", "type": "provider_error"}},
        )

    cache.store(prompt=prompt_text, response_json=_normalised_record(result), **store_kwargs)
    metrics.observe(
        result=result_label,
        model=req.model,
        request_type=decision.request_type,
        latency_seconds=time.perf_counter() - start,
        similarity=lookup.similarity,
    )
    return JSONResponse(
        build_completion_response(
            content=result.content,
            model=result.model,
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        ),
        headers=miss_headers,
    )


def _sse(chunk: dict) -> str:
    return f"data: {json.dumps(chunk)}\n\n"


async def _stream_from_cache(entry: dict, model: str):
    """A cache hit needs no real streaming; emit the stored answer at once."""
    cached = json.loads(entry["response"])
    completion_id, created = new_stream_context()
    yield _sse(build_stream_chunk(
        completion_id=completion_id, created=created, model=model,
        delta={"role": "assistant", "content": cached["content"]},
    ))
    yield _sse(build_stream_chunk(
        completion_id=completion_id, created=created, model=model,
        delta={}, finish_reason=cached.get("finish_reason", "stop"),
    ))
    yield "data: [DONE]\n\n"


async def _stream_from_provider(
    req, provider, prompt_text: str, store_kwargs: dict,
    *, start: float, result_label: str, request_type: str, similarity: float | None,
):
    """Stream a miss from the provider to the client while buffering the full
    text, then cache the complete response. If the stream fails partway we never
    reach the store call, so only complete answers are cached."""
    completion_id, created = new_stream_context()
    buffer: list[str] = []
    finish_reason = "stop"
    prompt_tokens = 0
    completion_tokens = 0

    # Opening chunk establishes the assistant role.
    yield _sse(build_stream_chunk(
        completion_id=completion_id, created=created, model=req.model,
        delta={"role": "assistant"},
    ))

    try:
        async for chunk in provider.stream(
            model=req.model,
            messages=req.messages,
            temperature=req.temperature,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
        ):
            if chunk.done:
                finish_reason = chunk.finish_reason or "stop"
                prompt_tokens = chunk.prompt_tokens
                completion_tokens = chunk.completion_tokens
                break
            buffer.append(chunk.delta)
            yield _sse(build_stream_chunk(
                completion_id=completion_id, created=created, model=req.model,
                delta={"content": chunk.delta},
            ))
    except httpx.HTTPError as exc:
        yield _sse({"error": {"message": f"Upstream provider error: {exc}", "type": "provider_error"}})
        yield "data: [DONE]\n\n"
        return

    yield _sse(build_stream_chunk(
        completion_id=completion_id, created=created, model=req.model,
        delta={}, finish_reason=finish_reason,
    ))
    yield "data: [DONE]\n\n"

    content = "".join(buffer)
    record = json.dumps({
        "content": content,
        "model": req.model,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    })
    cache.store(prompt=prompt_text, response_json=record, **store_kwargs)
    metrics.observe(
        result=result_label,
        model=req.model,
        request_type=request_type,
        latency_seconds=time.perf_counter() - start,
        similarity=similarity,
    )


# =====================================================================
# Metrics / admin / analytics endpoints
# =====================================================================


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    # Refresh the cache-size gauge at scrape time so it is always current.
    metrics.CACHE_ENTRIES.set(cache.entry_count())
    body, content_type = metrics.render()
    return Response(content=body, media_type=content_type)

from pydantic import BaseModel  # noqa: E402  (grouped with the admin API below)

from .config import settings  # noqa: E402


class InvalidateRequest(BaseModel):
    # by: system_prompt (raw text) | system_hash | model | context_key | provider | all
    by: str
    value: str | None = None


@app.post("/admin/invalidate")
async def admin_invalidate(body: InvalidateRequest):
    """Bulk-invalidate cache entries, e.g. after a system-prompt change or a
    model upgrade, or clear everything with by="all"."""
    try:
        deleted = cache.invalidate(by=body.by, value=body.value)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
    return {"deleted": deleted, "by": body.by, "value": body.value}


@app.get("/admin/stats")
async def admin_stats() -> dict:
    """Quick operational snapshot: cache size and recent hit rate."""
    log = cache.read_lookup_log()
    total = len(log)
    hits = sum(1 for e in log if e.get("hit"))
    return {
        "cache_entries": cache.entry_count(),
        "lookups_logged": total,
        "hit_rate": round(hits / total, 4) if total else 0.0,
        "default_threshold": settings.similarity_threshold,
    }


@app.get("/admin/tuner")
async def admin_tuner(thresholds: str = "0.80,0.85,0.90,0.95,0.98") -> dict:
    """Replay the recorded lookup distribution against candidate similarity
    thresholds and report the hit-rate/near-miss tradeoff for each.

    This is the core tuning tool: lower thresholds lift the hit rate but risk
    serving loosely-related answers; higher thresholds are safer but colder. The
    "near_miss" count at each threshold is how many real queries would convert to
    hits if the threshold dropped by 0.05 - low-risk wins to chase first.
    """
    candidates = sorted({float(t) for t in thresholds.split(",") if t.strip()})
    log = cache.read_lookup_log()
    total = len(log)
    sims = [e["similarity"] for e in log if e.get("similarity") is not None]

    curve = []
    for t in candidates:
        hits = sum(1 for s in sims if s >= t)
        near = sum(1 for s in sims if t - 0.05 <= s < t)
        curve.append({
            "threshold": round(t, 4),
            "hit_rate": round(hits / total, 4) if total else 0.0,
            "hits": hits,
            "near_miss_within_0.05": near,
        })

    return {
        "total_lookups": total,
        "lookups_with_neighbor": len(sims),
        "current_default_threshold": settings.similarity_threshold,
        "curve": curve,
        "note": "hit_rate is over all lookups; raising recall vs accuracy is the tradeoff.",
    }


class FeedbackRequest(BaseModel):
    request_type: str = "factual"
    good: bool
    note: str | None = None


@app.post("/feedback")
async def feedback(body: FeedbackRequest) -> dict:
    """Record whether a served cache hit was actually acceptable. Aggregated per
    request type, this is the signal for tuning adaptive thresholds with data."""
    cache.record_feedback(request_type=body.request_type, good=body.good, note=body.note)
    return {"recorded": True}


@app.get("/admin/feedback/stats")
async def feedback_stats() -> dict:
    """Aggregate feedback per request type and suggest a threshold nudge: a high
    rate of bad hits means matches are too loose, so raise that type's threshold."""
    entries = cache.read_feedback()
    by_type: dict[str, dict] = {}
    for e in entries:
        bucket = by_type.setdefault(e["request_type"], {"good": 0, "bad": 0})
        bucket["good" if e.get("good") else "bad"] += 1

    suggestions = {}
    for rtype, counts in by_type.items():
        total = counts["good"] + counts["bad"]
        bad_rate = counts["bad"] / total if total else 0.0
        if bad_rate > 0.2:
            suggestions[rtype] = "raise threshold (too many loose matches)"
        elif bad_rate < 0.05 and total >= 10:
            suggestions[rtype] = "threshold could be lowered to lift hit rate"
        else:
            suggestions[rtype] = "threshold looks balanced"

    return {"by_request_type": by_type, "suggestions": suggestions}


@app.get("/admin/near-misses")
async def near_misses(band: float = 0.1, limit: int = 20) -> dict:
    """Surface misses whose best match landed just below the threshold.

    These are the queries that would have become hits with a slightly lower
    threshold: the highest-value, lowest-risk tuning opportunities. We report how
    many fell in the [threshold-band, threshold) window, their average similarity,
    and the closest recent examples. A cluster of near-misses often points at a
    query-normalisation win (stripping filler words before embedding)."""
    log = cache.read_lookup_log()
    near = []
    for e in log:
        sim = e.get("similarity")
        if e.get("hit") or sim is None:
            continue
        thr = e.get("threshold", settings.similarity_threshold)
        if thr - band <= sim < thr:
            near.append(e)

    near.sort(key=lambda e: e["similarity"], reverse=True)
    avg = round(sum(e["similarity"] for e in near) / len(near), 4) if near else None
    return {
        "near_miss_count": len(near),
        "total_lookups": len(log),
        "band": band,
        "average_similarity": avg,
        "closest": [
            {
                "similarity": round(e["similarity"], 4),
                "threshold": e.get("threshold"),
                "request_type": e.get("request_type"),
            }
            for e in near[:limit]
        ],
    }
