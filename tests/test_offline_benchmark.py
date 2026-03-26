from __future__ import annotations

import json
from pathlib import Path

from src.eval.offline_benchmark import (
    BenchmarkCase,
    evaluate_retrieval,
    evaluate_routing,
    load_cases,
)


class _StubRouteEngine:
    def route(self, request):  # noqa: ANN001
        class _Decision:
            need_type = "need4"
            question_type = "generation"
            confidence = 0.88
            fallback_needed = False

        return _Decision()


class _StubRetriever:
    def retrieve(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return [
            {"chunk_id": "id-1", "text": "social media election campaign"},
            {"chunk_id": "id-2", "text": "other content"},
        ]


def test_load_cases(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"case_id": "c1", "user_question": "q1"}, ensure_ascii=False),
                json.dumps({"case_id": "c2", "user_question": "q2"}, ensure_ascii=False),
            ]
        ),
        encoding="utf-8",
    )
    cases = load_cases(path)
    assert len(cases) == 2
    assert cases[0].case_id == "c1"


def test_evaluate_routing() -> None:
    cases = [
        BenchmarkCase(
            case_id="r1",
            user_question="请按二年级地理出题",
            expected_need_type="need4",
            expected_question_type="generation",
        )
    ]
    out = evaluate_routing(cases, _StubRouteEngine())
    assert out["summary"]["need_type_accuracy"] == 1.0
    assert out["summary"]["question_type_accuracy"] == 1.0


def test_evaluate_retrieval() -> None:
    cases = [
        BenchmarkCase(
            case_id="k1",
            user_question="social media election",
            expected_keywords=["election"],
        )
    ]
    out = evaluate_retrieval(cases, _StubRetriever(), top_k=5, threshold=0.0)
    assert out["summary"]["cases"] == 1
    assert out["summary"]["p_at_1"] > 0
