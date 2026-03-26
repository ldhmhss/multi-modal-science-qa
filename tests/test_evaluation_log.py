from __future__ import annotations

import json
from pathlib import Path

from src.mcp_tools.evaluation_log import EvaluationLogService, mcp_evaluation_log


def test_mcp_evaluation_log_writes_json_line(tmp_path: Path) -> None:
    service = EvaluationLogService()
    original_path = service.settings.evaluation_log_path
    service.settings.evaluation_log_path = tmp_path / "evaluation.log"
    try:
        resp = mcp_evaluation_log(
            {
                "module": "unit_test",
                "log_type": "evaluation",
                "content": {"accuracy": 0.99},
                "timestamp": 1730000000000,
                "session_id": "s-test",
            },
            service=service,
        )
        assert resp["code"] == 200
        lines = service.settings.evaluation_log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["module"] == "unit_test"
        assert row["log_type"] == "evaluation"
    finally:
        service.settings.evaluation_log_path = original_path
