"""Provider routing.

The cache layer is provider-agnostic, but a cached response from one provider
must never be served for a different provider (the context key already encodes
the provider, so this just picks who handles a miss). Routing is by model name:
anything starting with "mock" goes to the mock provider, everything else to
Ollama. Adding Anthropic/OpenAI later is a matter of another prefix rule here.
"""

from __future__ import annotations

from .base import BaseProvider, ProviderResult, StreamChunk
from .mock import MockProvider
from .ollama import OllamaProvider

_ollama = OllamaProvider()
_mock = MockProvider()


def get_provider(model: str) -> BaseProvider:
    if model.startswith("mock"):
        return _mock
    return _ollama


__all__ = [
    "BaseProvider",
    "ProviderResult",
    "StreamChunk",
    "get_provider",
    "OllamaProvider",
    "MockProvider",
]
