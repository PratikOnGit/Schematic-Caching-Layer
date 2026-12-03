"""Central configuration, loaded from environment variables or a .env file.

Every tunable the service exposes lives here so operators can change behaviour
without touching code. Defaults are chosen to work out of the box against the
docker-compose stack.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CACHE_",
        extra="ignore",
    )

    # --- Redis / vector index ---
    redis_url: str = "redis://localhost:6379"
    index_name: str = "llm_semantic_cache"
    index_prefix: str = "cache"

    # --- Embeddings ---
    # all-MiniLM-L6-v2 is small, fast, CPU-friendly and produces 384-dim vectors.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dims: int = 384

    # --- Similarity / cache policy ---
    # Cosine similarity above this counts as a cache hit. The local MiniLM model
    # scores paraphrases lower than OpenAI embeddings do, so 0.90 is a better
    # starting point than the oft-quoted 0.95. The Phase 3 tuner refines this.
    similarity_threshold: float = 0.90

    # Per-request-type thresholds (adaptive thresholds). Classification tasks have
    # a constrained answer space and tolerate looser matches; creative generation
    # needs near-exact matches or it risks serving a stale "creative" answer.
    threshold_classification: float = 0.88
    threshold_creative: float = 0.98

    # --- TTL tiers (seconds) ---
    # Stable/factual answers can live a long time; time-sensitive ones should
    # expire quickly; truly volatile prompts are not cached at all.
    ttl_stable_seconds: int = 86400     # 24h
    default_ttl_seconds: int = 21600    # 6h (the "default" tier)
    ttl_volatile_seconds: int = 3600    # 1h

    # --- Providers ---
    ollama_base_url: str = "http://localhost:11434"
    # Fallback provider used when Ollama is unreachable, handy for load tests.
    enable_mock_provider: bool = True
    request_timeout_seconds: float = 120.0

    # --- Cost model (for savings estimates) ---
    # Our local Ollama/mock calls are free, but the business case is "what this
    # would save in front of a paid API". These default to OpenAI gpt-4o-mini
    # pricing (USD per 1,000 tokens); override for your real provider/model.
    cost_per_1k_prompt_tokens: float = 0.00015
    cost_per_1k_completion_tokens: float = 0.0006


settings = Settings()
