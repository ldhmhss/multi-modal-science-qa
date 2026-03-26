from __future__ import annotations

from src.eval.load_test import RequestRecord, summarize


def test_load_test_summary() -> None:
    records = [
        RequestRecord(ok=True, latency_ms=10.0, status_code=200),
        RequestRecord(ok=True, latency_ms=20.0, status_code=200),
        RequestRecord(ok=False, latency_ms=30.0, status_code=500, error="x"),
    ]
    out = summarize(records, elapsed_seconds=1.0)
    assert out["total_requests"] == 3
    assert out["ok_requests"] == 2
    assert out["error_requests"] == 1
    assert out["latency_ms"]["p95"] >= out["latency_ms"]["p50"]
