"""Prove the system-prompt-change story: isolation plus targeted invalidation.

    docker compose exec -T app python scripts/verify_system_prompt_change.py

Shows that (1) changing the system prompt already isolates cache entries so a new
prompt never serves an old answer, and (2) you can purge the old prompt's entries
by its raw text, leaving other prompts' entries untouched.
"""

from __future__ import annotations

import httpx

APP = "http://localhost:8080"
SYS_A = "You are a terse assistant. Answer in one short sentence."
SYS_B = "You are a verbose, friendly tutor. Explain thoroughly."
Q = "What is caching?"


def ask(system: str) -> str:
    r = httpx.post(
        f"{APP}/v1/chat/completions",
        json={"model": "mock", "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": Q},
        ], "temperature": 0.0},
        timeout=30,
    )
    return r.headers.get("X-Cache", "?")


def line(label, state):
    print(f"  {label:48} -> {state}")


def main() -> int:
    httpx.post(f"{APP}/admin/invalidate", json={"by": "all"}, timeout=30)
    print("Cache cleared.\n")

    print("Same question under system prompt A:")
    line("first call (A)", ask(SYS_A))               # MISS
    line("repeat  (A)", ask(SYS_A))                   # HIT

    print("\nSystem prompt changes to B (isolation - no stale reuse):")
    line("first call (B)", ask(SYS_B))               # MISS, not served A's answer
    line("repeat  (B)", ask(SYS_B))                   # HIT

    print("\nPurge only prompt A's entries by its raw text:")
    deleted = httpx.post(f"{APP}/admin/invalidate", json={"by": "system_prompt", "value": SYS_A}, timeout=30).json()
    print(f"  invalidate by system_prompt=A -> {deleted}")

    print("\nAfter purge:")
    line("call (A) is cold again", ask(SYS_A))        # MISS (A purged)
    line("call (B) still cached", ask(SYS_B))         # HIT (B untouched)

    print("\nExpected: A MISS/HIT, B MISS/HIT isolated, delete removes 1, "
          "then A MISS and B HIT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
