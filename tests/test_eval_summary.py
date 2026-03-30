from __future__ import annotations

from src.eval.eval_summary import (
    build_eval_summary,
    summarize_rag_assessment,
    summarize_route_assessment,
)


def _collect_lines(summary: dict) -> str:
    lines: list[str] = []
    for item in summary.get("overall_highlights", []):
        lines.append(str(item))
    for section in summary.get("sections", []):
        for item in section.get("highlights", []):
            lines.append(str(item))
    return "\n".join(lines)


def test_summarize_route_assessment_hides_sample_count() -> None:
    result = {
        "metrics": {
            "question_type_accuracy": 0.98,
            "intent_accuracy": 0.97,
            "joint_accuracy": 0.96,
        },
        "total": 30,
    }

    summary = summarize_route_assessment(result)
    text = _collect_lines(summary)

    assert summary["overall_status"] == "pass"
    assert "\u9898\u578b\u51c6\u786e\u7387" in text
    assert "\u6837\u672c\u6570" not in text


def test_summarize_rag_assessment_includes_retrieval_latency_and_hides_sample_count() -> None:
    result = {
        "metrics": {
            "retrieval_hit_rate": 1.0,
            "policy_answerable_rate": 1.0,
            "top1_answer_match_rate": 0.9,
            "top3_answer_match_rate": 0.95,
            "retrieval_avg_ms": 123.4,
            "retrieval_p95_ms": 234.5,
        },
        "total": 30,
    }

    summary = summarize_rag_assessment(result)
    text = _collect_lines(summary)

    assert summary["overall_status"] == "pass"
    assert "\u5e73\u5747\u68c0\u7d22\u8017\u65f6" in text
    assert "P95 \u68c0\u7d22\u8017\u65f6" in text
    assert "\u6837\u672c\u6570" not in text


def test_build_eval_summary_returns_existing_summary_without_mutation() -> None:
    existing = {
        "overall_status": "pass",
        "overall_status_text": "\u901a\u8fc7",
        "overall_highlights": ["ok"],
        "sections": [{"key": "rag", "highlights": ["fine"]}],
    }

    summary = build_eval_summary("rag", {"summary": existing})

    assert summary == existing
