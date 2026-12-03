"""The semantic cache itself: a Redis vector index plus the lookup/store logic.

Each cache entry is a Redis hash holding the original prompt, the full captured
response, bookkeeping metadata, and the prompt embedding. Lookups are nearest
-neighbour searches scoped to a single context_key (see keys.py), so we only
ever match requests that are compatible in provider, model, system prompt and
generation parameters.

We lean on RedisVL for schema management and vector queries, but keep the record
shape and distance maths explicit so the behaviour is easy to reason about.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import settings
from .embeddings import embedder


@dataclass
class LookupResult:
    """Outcome of a cache lookup.

    We always return the nearest neighbour we found (if any), even on a miss, so
    the near-miss analyser in the monitoring layer can study queries that landed
    just below the threshold.
    """

    hit: bool
    similarity: float | None
    entry: dict[str, Any] | None
    redis_key: str | None
    # The embedding computed for the lookup, exposed so callers can reuse it when
    # storing a fresh response after a miss (avoids embedding the prompt twice).
    embedding: np.ndarray | None = None


def _vector_to_bytes(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


class SemanticCache:
    def __init__(self) -> None:
        self._index = None  # lazily built RedisVL SearchIndex

    # -- index lifecycle -------------------------------------------------

    def _schema_dict(self) -> dict[str, Any]:
        return {
            "index": {
                "name": settings.index_name,
                "prefix": settings.index_prefix,
                "storage_type": "hash",
            },
            "fields": [
                {"name": "context_key", "type": "tag"},
                {"name": "system_hash", "type": "tag"},
                {"name": "model", "type": "tag"},
                {"name": "provider", "type": "tag"},
                {"name": "prompt", "type": "text"},
                {"name": "response", "type": "text"},
                {"name": "created_at", "type": "numeric"},
                {"name": "ttl_seconds", "type": "numeric"},
                {"name": "hit_count", "type": "numeric"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": settings.embedding_dims,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
            ],
        }

    def connect(self) -> None:
        """Create (or attach to) the Redis vector index. Safe to call repeatedly."""
        if self._index is not None:
            return

        from redisvl.index import SearchIndex

        schema = self._schema_dict()
        try:
            index = SearchIndex.from_dict(schema, redis_url=settings.redis_url)
        except TypeError:
            # Older/newer RedisVL where connection is passed separately.
            index = SearchIndex.from_dict(schema)
            index.connect(settings.redis_url)

        # overwrite=False keeps existing data across restarts; the call is a
        # no-op if an index with this schema already exists.
        index.create(overwrite=False)
        self._index = index

    @property
    def index(self):
        if self._index is None:
            self.connect()
        return self._index

    def _client(self):
        """Underlying redis-py client, for the handful of raw operations
        (hit-count increments, tag-based invalidation) that RedisVL does not
        cover directly."""
        return self.index.client

    # -- core operations -------------------------------------------------

    def lookup(
        self,
        prompt: str,
        context_key: str,
        embedding: np.ndarray | None = None,
        threshold: float | None = None,
    ) -> LookupResult:
        """Embed the prompt and find the most similar cached entry within the
        given context_key. Returns the nearest neighbour and whether it clears
        the similarity threshold. Pass a precomputed embedding to skip re-encoding,
        or a threshold to override the global default (adaptive thresholds)."""
        from redisvl.query import VectorQuery
        from redisvl.query.filter import Tag

        if threshold is None:
            threshold = settings.similarity_threshold
        if embedding is None:
            embedding = embedder.embed(prompt)
        query = VectorQuery(
            vector=embedding.tolist(),
            vector_field_name="embedding",
            return_fields=[
                "context_key",
                "model",
                "provider",
                "prompt",
                "response",
                "created_at",
                "hit_count",
            ],
            num_results=1,
            filter_expression=Tag("context_key") == context_key,
        )
        results = self.index.query(query)
        if not results:
            return LookupResult(
                hit=False,
                similarity=None,
                entry=None,
                redis_key=None,
                embedding=embedding,
            )

        best = results[0]
        # Redis reports cosine *distance*; similarity is 1 - distance.
        distance = float(best.get("vector_distance", 1.0))
        similarity = 1.0 - distance
        redis_key = best.get("id")
        hit = similarity >= threshold

        if hit:
            self._register_hit(redis_key)

        return LookupResult(
            hit=hit,
            similarity=similarity,
            entry=best,
            redis_key=redis_key,
            embedding=embedding,
        )

    def _register_hit(self, redis_key: str | None) -> None:
        if not redis_key:
            return
        try:
            self._client().hincrby(redis_key, "hit_count", 1)
        except Exception:
            # Hit counting is best-effort telemetry; never fail a lookup over it.
            pass

    def store(
        self,
        *,
        prompt: str,
        response_json: str,
        context_key: str,
        system_hash: str,
        model: str,
        provider: str,
        ttl_seconds: int | None = None,
        embedding: np.ndarray | None = None,
    ) -> str:
        """Persist a completed response alongside its prompt embedding.

        Returns the Redis key of the stored entry. A ttl_seconds of 0 (or
        negative) means "do not cache", in which case nothing is written.
        """
        ttl = settings.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            return ""

        if embedding is None:
            embedding = embedder.embed(prompt)

        entry_id = uuid.uuid4().hex
        redis_key = f"{settings.index_prefix}:{entry_id}"
        record = {
            "context_key": context_key,
            "system_hash": system_hash,
            "model": model,
            "provider": provider,
            "prompt": prompt,
            "response": response_json,
            "created_at": time.time(),
            "ttl_seconds": ttl,
            "hit_count": 0,
            "embedding": _vector_to_bytes(embedding),
        }

        self.index.load(data=[record], keys=[redis_key], ttl=ttl)
        return redis_key

    # -- invalidation ----------------------------------------------------

    _INVALIDATION_FIELDS = {
        "system_hash": "system_hash",
        "model": "model",
        "context_key": "context_key",
        "provider": "provider",
    }

    def invalidate(self, by: str, value: str | None = None) -> int:
        """Delete cache entries in bulk.

        by="all" clears every entry. Otherwise:
          * by="system_prompt" takes the raw system prompt text and invalidates
            every entry made with it - the natural call when a feature's system
            prompt changes (you have the text, not its hash).
          * by one of system_hash, model, context_key or provider matches that
            tag directly (e.g. invalidate every entry for a model after a model
            upgrade).
        Returns how many entries were removed.
        """
        from redisvl.query import FilterQuery
        from redisvl.query.filter import Tag

        if by == "all":
            filter_expression = "*"
        elif by == "system_prompt":
            # Hash the raw prompt text to the same system_hash entries are tagged
            # with, so callers can purge by the prompt they just changed.
            from .keys import system_prompt_hash

            filter_expression = Tag("system_hash") == system_prompt_hash(value)
        else:
            field = self._INVALIDATION_FIELDS.get(by)
            if field is None:
                raise ValueError(f"Unknown invalidation field: {by!r}")
            if value is None:
                raise ValueError(f"A value is required to invalidate by {by!r}")
            filter_expression = Tag(field) == value

        query = FilterQuery(
            filter_expression=filter_expression,
            return_fields=["context_key"],
            num_results=10000,
        )
        results = self.index.query(query)
        keys = [r["id"] for r in results if r.get("id")]
        if keys:
            self._client().delete(*keys)
        return len(keys)

    # -- lookup telemetry (feeds the tuner and near-miss analyser) --------

    _LOOKUP_LOG_KEY = "telemetry:lookup_log"
    _LOOKUP_LOG_MAX = 10000

    def record_lookup(
        self,
        *,
        similarity: float | None,
        hit: bool,
        request_type: str,
        threshold: float,
        ttl_tier: str,
    ) -> None:
        """Append one lookup outcome to a capped Redis list. Best-effort; never
        allowed to disrupt the request path."""
        import json

        entry = {
            "ts": time.time(),
            "similarity": similarity,
            "hit": hit,
            "request_type": request_type,
            "threshold": threshold,
            "ttl_tier": ttl_tier,
        }
        try:
            client = self._client()
            client.lpush(self._LOOKUP_LOG_KEY, json.dumps(entry))
            client.ltrim(self._LOOKUP_LOG_KEY, 0, self._LOOKUP_LOG_MAX - 1)
        except Exception:
            pass

    def read_lookup_log(self, limit: int = 10000) -> list[dict]:
        import json

        try:
            raw = self._client().lrange(self._LOOKUP_LOG_KEY, 0, limit - 1)
        except Exception:
            return []
        return [json.loads(x) for x in raw]

    # -- hit-quality feedback (for adaptive-threshold tuning) -------------

    _FEEDBACK_KEY = "telemetry:feedback"
    _FEEDBACK_MAX = 10000

    def record_feedback(self, *, request_type: str, good: bool, note: str | None = None) -> None:
        import json

        entry = {"ts": time.time(), "request_type": request_type, "good": good, "note": note}
        try:
            client = self._client()
            client.lpush(self._FEEDBACK_KEY, json.dumps(entry))
            client.ltrim(self._FEEDBACK_KEY, 0, self._FEEDBACK_MAX - 1)
        except Exception:
            pass

    def read_feedback(self, limit: int = 10000) -> list[dict]:
        import json

        try:
            raw = self._client().lrange(self._FEEDBACK_KEY, 0, limit - 1)
        except Exception:
            return []
        return [json.loads(x) for x in raw]

    # -- stats -----------------------------------------------------------

    def entry_count(self) -> int:
        try:
            info = self.index.info()
            return int(info.get("num_docs", 0))
        except Exception:
            return 0


# Shared process-wide cache.
cache = SemanticCache()
