from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.config import get_settings


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_log_rows(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as file:
        for line in file:
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    return rows


def summarize_online_metrics(rows: list[dict[str, Any]], recent_days: int = 7) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - max(1, recent_days) * 24 * 3600 * 1000

    filtered = [row for row in rows if _safe_int(row.get("timestamp"), 0) >= cutoff_ms]

    by_type = Counter(str(row.get("log_type", "")) for row in filtered)
    by_module = Counter(str(row.get("module", "")) for row in filtered)

    error_count = int(by_type.get("error", 0))
    total = len(filtered)
    error_rate = (error_count / total) if total else 0.0

    module_success: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "errors": 0})
    latency_values: list[float] = []
    chat_turn_need = Counter()

    for row in filtered:
        module = str(row.get("module", ""))
        log_type = str(row.get("log_type", ""))
        module_success[module]["total"] += 1
        if log_type == "error":
            module_success[module]["errors"] += 1

        content = row.get("content")
        if isinstance(content, dict):
            latency = _safe_float(content.get("latency_ms"), -1.0)
            if latency >= 0:
                latency_values.append(latency)
            need_type = str(content.get("need_type", ""))
            if need_type:
                chat_turn_need[need_type] += 1

    module_stats = {}
    for module, stat in module_success.items():
        total_m = stat["total"]
        errors_m = stat["errors"]
        module_stats[module] = {
            "total": total_m,
            "errors": errors_m,
            "success_rate": round((1 - errors_m / total_m), 6) if total_m else 0.0,
        }

    if latency_values:
        sorted_latency = sorted(latency_values)
        p95_idx = int(0.95 * (len(sorted_latency) - 1))
        latency_summary = {
            "count": len(latency_values),
            "avg_ms": round(statistics.mean(latency_values), 6),
            "p95_ms": round(sorted_latency[p95_idx], 6),
            "max_ms": round(max(latency_values), 6),
        }
    else:
        latency_summary = {"count": 0, "avg_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}

    return {
        "window_days": recent_days,
        "row_count": total,
        "by_log_type": dict(by_type),
        "by_module": dict(by_module),
        "error_rate": round(error_rate, 6),
        "module_stats": module_stats,
        "latency": latency_summary,
        "chat_turn_need_distribution": dict(chat_turn_need),
    }


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Summarize online metrics from evaluation log.")
    parser.add_argument("--log-path", type=Path, default=settings.evaluation_log_path)
    parser.add_argument("--recent-days", type=int, default=7)
    parser.add_argument("--output", type=Path, default=settings.log_dir / "online_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_log_rows(args.log_path)
    summary = summarize_online_metrics(rows, recent_days=args.recent_days)
    payload = {
        "generated_at": int(time.time() * 1000),
        "log_path": str(args.log_path),
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
