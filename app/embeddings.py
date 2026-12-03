"""Prompt embedding using a local sentence-transformers model.

This is the free alternative to OpenAI's text-embedding-3-small. The model runs
on CPU, needs no API key, and only touches the network once to download weights
on first use. Embeddings are L2-normalised so cosine similarity reduces to a dot
product, which is what the Redis vector index expects for the COSINE metric.
"""

from __future__ import annotations

import threading

import numpy as np

from .config import settings


class Embedder:
    """Thin, lazily-initialised wrapper around a SentenceTransformer model.

    The model is heavy to load (a few hundred MB), so we load it once on first
    use and guard initialisation with a lock in case several requests arrive
    together at startup.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.embedding_model
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # Imported lazily so the rest of the app (and its tests) do
                    # not pay the import cost unless embeddings are needed.
                    from sentence_transformers import SentenceTransformer

                    # Pin torch to a single thread per embed. Each request embeds
                    # on a worker thread (see the proxy), so letting one embed
                    # fan out across all cores just oversubscribes the CPU when
                    # many requests run at once. One thread per embed lets the
                    # thread pool run many embeds in parallel across the cores.
                    try:
                        import torch

                        torch.set_num_threads(1)
                    except Exception:
                        pass

                    self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def dims(self) -> int:
        return settings.embedding_dims

    def embed(self, text: str) -> np.ndarray:
        """Return a single normalised float32 embedding for a piece of text."""
        model = self._ensure_model()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.astype(np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed many texts at once (used by the threshold tuner and tests)."""
        model = self._ensure_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)


# Shared process-wide embedder.
embedder = Embedder()
