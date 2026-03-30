from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def load_latest_eval(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def save_latest_eval(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def build_latest_eval_payload(
    *,
    eval_type: str,
    job_id: str,
    status: str,
    result: dict[str, Any] | None = None,
    error: str = "",
) -> dict[str, Any]:
    safe_result = result if isinstance(result, dict) else None
    metrics = safe_result.get("metrics", {}) if safe_result else {}
    summary = safe_result.get("summary", {}) if safe_result else {}
    return {
        "saved_at_ms": int(time.time() * 1000),
        "eval_type": str(eval_type or ""),
        "job_id": str(job_id or ""),
        "status": str(status or ""),
        "error": str(error or ""),
        "metrics": metrics if isinstance(metrics, dict) else {},
        "summary": summary if isinstance(summary, dict) else {},
        "result": safe_result,
    }
