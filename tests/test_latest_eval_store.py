from __future__ import annotations

from src.eval.latest_eval_store import build_latest_eval_payload, load_latest_eval, save_latest_eval


def test_latest_eval_store_roundtrip(tmp_path) -> None:
    path = tmp_path / "latest_eval_result.json"
    payload = build_latest_eval_payload(
        eval_type="infra",
        job_id="eval-123",
        status="completed",
        result={
            "metrics": {"docker_ready": 1.0},
            "summary": {
                "overall_status": "pass",
                "docker": {"status": "pass"},
            },
        },
    )
    save_latest_eval(path, payload)

    loaded = load_latest_eval(path)
    assert loaded is not None
    assert loaded["eval_type"] == "infra"
    assert loaded["metrics"]["docker_ready"] == 1.0
    assert loaded["summary"]["overall_status"] == "pass"
    assert loaded["result"]["summary"]["docker"]["status"] == "pass"
