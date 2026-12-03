"""Cache policies: TTL tiers, request-type classification, adaptive thresholds.

Two independent decisions are made per request from the prompt text:

  * How long may the answer be cached (TTL tier), and may it be cached at all?
    Factual/definitional prompts are stable and get a long TTL. Prompts that
    reference the present ("today", "latest", stock prices, weather) get a short
    TTL or bypass the cache entirely so users never get stale time-sensitive
    answers.

  * How similar must a past prompt be to count as a hit (adaptive threshold)?
    Classification-style prompts have a small, constrained answer space and
    tolerate looser matches. Creative prompts need near-exact matches, otherwise
    a slightly different prompt would be served a previous creative answer.

Everything is keyword-driven and configurable. It is intentionally simple and
explainable rather than a learned model, but the /feedback endpoint records
real hit-quality signals so the thresholds can be tuned with data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import settings

# Prompts mentioning the present moment must not serve stale answers. The most
# volatile of these bypass the cache; the rest get a short TTL.
_NO_CACHE_PATTERNS = [
    r"\bright now\b", r"\bat the moment\b", r"\bbreaking news\b",
    r"\bweather\b", r"\bstock price\b", r"\bscore\b", r"\bwho is winning\b",
]
_VOLATILE_PATTERNS = [
    r"\btoday\b", r"\btonight\b", r"\bthis (week|month|year)\b", r"\bcurrent(ly)?\b",
    r"\blatest\b", r"\brecent(ly)?\b", r"\bnow\b", r"\bnews\b", r"\bprice\b",
    r"\bthis morning\b", r"\byesterday\b", r"\btomorrow\b",
]
# Definitional / factual phrasing tends to be stable over time.
_STABLE_PATTERNS = [
    r"\bwhat is\b", r"\bwhat are\b", r"\bexplain\b", r"\bdefine\b", r"\bdefinition of\b",
    r"\bhow does\b", r"\bhow do\b", r"\bdifference between\b", r"\bhistory of\b",
    r"\bwhy is\b", r"\bwhat does\b",
]

_CREATIVE_PATTERNS = [
    r"\bwrite (a|an|me)\b", r"\bpoem\b", r"\bhaiku\b", r"\bstory\b", r"\bcompose\b",
    r"\bimagine\b", r"\bbrainstorm\b", r"\blyrics\b", r"\bjoke\b", r"\bcreative\b",
    r"\binvent\b", r"\bgenerate .* (names|ideas)\b",
]
_CLASSIFICATION_PATTERNS = [
    r"\bclassif", r"\bcategor", r"\bsentiment\b", r"\blabel\b", r"\btrue or false\b",
    r"\byes or no\b", r"\bis this\b", r"\bwhich category\b", r"\bpositive or negative\b",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text) for p in patterns)


@dataclass
class PolicyDecision:
    cache_enabled: bool   # may this request use the cache at all?
    threshold: float      # similarity threshold for counting a hit
    ttl_seconds: int      # TTL to store a fresh answer with
    ttl_tier: str         # human label: stable | default | volatile | no_cache
    request_type: str     # factual | classification | creative


def classify(prompt_text: str) -> PolicyDecision:
    text = prompt_text.lower()

    # --- request type -> adaptive threshold ---
    if _matches_any(text, _CREATIVE_PATTERNS):
        request_type = "creative"
        threshold = settings.threshold_creative
    elif _matches_any(text, _CLASSIFICATION_PATTERNS):
        request_type = "classification"
        threshold = settings.threshold_classification
    else:
        request_type = "factual"
        threshold = settings.similarity_threshold

    # --- TTL tier -> freshness ---
    if _matches_any(text, _NO_CACHE_PATTERNS):
        return PolicyDecision(False, threshold, 0, "no_cache", request_type)
    if _matches_any(text, _VOLATILE_PATTERNS):
        return PolicyDecision(True, threshold, settings.ttl_volatile_seconds, "volatile", request_type)
    if _matches_any(text, _STABLE_PATTERNS):
        return PolicyDecision(True, threshold, settings.ttl_stable_seconds, "stable", request_type)
    return PolicyDecision(True, threshold, settings.default_ttl_seconds, "default", request_type)
