"""Smoke test of a running API (used by CI against the Docker container).

Usage: ``python scripts/deployment_test.py http://localhost:8000``

Checks health, both horizons, payload validation, the P95 latency target
(< 2 s over 30 calls) and the Prometheus endpoint. Exits non-zero on failure.
"""

from __future__ import annotations

import statistics
import sys
import time

import httpx


def main(base: str) -> int:
    c = httpx.Client(base_url=base.rstrip("/"), timeout=30)
    for _ in range(60):  # wait for start-up
        try:
            if c.get("/health").status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    health = c.get("/health").json()
    assert health["status"] == "ok", health
    assert set(health["models"]) == {"h1", "d1"}, health

    lat = []
    for i in range(30):
        horizon = "d1" if i % 2 else "h1"
        t = time.perf_counter()
        r = c.get("/forecast", params={"horizon": horizon})
        lat.append(time.perf_counter() - t)
        assert r.status_code == 200, r.text
        assert len(r.json()["points"]) == (96 if horizon == "d1" else 4)
    p95 = statistics.quantiles(lat, n=20)[-1]
    assert p95 < 2.0, f"P95 latency {p95:.3f}s exceeds 2s"

    bad = c.post("/forecast", json={"horizon": "h1", "history": [{"time": "2025-01-01T00:07:00"}]})
    assert bad.status_code == 422, bad.text
    metrics = c.get("/metrics").text
    assert "energy_forecasts_total" in metrics and "energy_model_version" in metrics

    print(f"deployment test passed: models {health['models']}, P95 latency {p95 * 1000:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"))
