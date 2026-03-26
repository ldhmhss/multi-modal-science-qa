from __future__ import annotations

from src.eval.online_metrics import summarize_online_metrics


def test_summarize_online_metrics_basic() -> None:
    now = 1731000000000
    rows = [
        {
            "module": "chat_turn",
            "log_type": "evaluation",
            "timestamp": now,
            "content": {"latency_ms": 80.0, "need_type": "need1"},
        },
        {
            "module": "chat_turn",
            "log_type": "error",
            "timestamp": now,
            "content": {"latency_ms": 120.0, "need_type": "need3"},
        },
    ]
    out = summarize_online_metrics(rows, recent_days=3650)
    assert out["row_count"] == 2
    assert out["by_log_type"]["evaluation"] == 1
    assert out["by_log_type"]["error"] == 1
    assert out["latency"]["count"] == 2
    assert "chat_turn" in out["module_stats"]
