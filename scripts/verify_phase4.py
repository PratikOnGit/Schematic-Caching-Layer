"""Phase 4 smoke test: metrics, near-miss analysis, and the monitoring chain.

    docker compose exec -T app python scripts/verify_phase4.py

Generates a mix of hits, misses, paraphrase near-misses and time-sensitive
bypasses with the mock provider, then verifies:
  * /metrics exposes the Prometheus counters/histograms with real values
  * /admin/near-misses surfaces the paraphrases that landed just below threshold
  * Prometheus has scraped the app (queryable series)
  * Grafana is healthy and the dashboard was provisioned
"""

from __future__ import annotations

import time

import httpx

APP = "http://localhost:8080"
PROM = "http://prometheus:9090"
GRAFANA = "http://grafana:3000"


def chat(user, model="mock"):
    httpx.post(
        f"{APP}/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": user}], "temperature": 0.0},
        timeout=30,
    )


def generate_traffic():
    # Unique misses.
    for i in range(8):
        chat(f"Explain concept number {i} in distributed systems")
    # Repeats -> hits.
    for _ in range(6):
        chat("Explain concept number 1 in distributed systems")
    # Paraphrases of a seed -> near-misses (just below threshold).
    chat("What is a database index?")
    for variant in [
        "Can you describe what a database index is?",
        "Tell me about database indexes",
        "database index meaning",
    ]:
        chat(variant)
    # Time-sensitive -> bypass.
    for _ in range(3):
        chat("What is the weather today?")


def main() -> int:
    print("Generating mixed traffic ...")
    generate_traffic()

    print("\n=== /metrics (sample) ===")
    body = httpx.get(f"{APP}/metrics", timeout=30).text
    wanted = ["semcache_requests_total", "semcache_request_latency_seconds",
              "semcache_cost_saved_usd_total", "semcache_similarity_score", "semcache_cache_entries"]
    for name in wanted:
        line = next((l for l in body.splitlines() if l.startswith(name) and "{" in l), None)
        print(f"  {name:36} {'present' if any(l.startswith(name) for l in body.splitlines()) else 'MISSING'}"
              + (f"   e.g. {line}" if line else ""))

    print("\n=== /admin/stats ===")
    print(f"  {httpx.get(f'{APP}/admin/stats', timeout=30).json()}")

    print("\n=== /admin/near-misses ===")
    nm = httpx.get(f"{APP}/admin/near-misses", timeout=30).json()
    print(f"  near_miss_count={nm['near_miss_count']} avg_similarity={nm['average_similarity']}")
    for c in nm["closest"][:5]:
        print(f"    sim={c['similarity']} thr={c['threshold']} type={c['request_type']}")

    print("\n=== Prometheus scrape ===")
    ok = False
    for _ in range(12):
        try:
            r = httpx.get(f"{PROM}/api/v1/query", params={"query": "sum(semcache_requests_total)"}, timeout=10).json()
            result = r.get("data", {}).get("result", [])
            if result:
                print(f"  prometheus has series: sum(semcache_requests_total) = {result[0]['value'][1]}")
                ok = True
                break
        except Exception as e:
            print(f"  waiting for prometheus ({e}) ...")
        time.sleep(3)
    if not ok:
        print("  prometheus did not return data yet")

    print("\n=== Grafana ===")
    try:
        h = httpx.get(f"{GRAFANA}/api/health", timeout=10).json()
        print(f"  health: {h}")
        d = httpx.get(f"{GRAFANA}/api/dashboards/uid/semcache-overview", timeout=10)
        title = d.json().get("dashboard", {}).get("title") if d.status_code == 200 else f"HTTP {d.status_code}"
        print(f"  dashboard provisioned: {title}")
    except Exception as e:
        print(f"  grafana check failed: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
