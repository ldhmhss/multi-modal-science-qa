from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from src.config import get_settings
from src.retrieval.retriever import Retriever
from src.routing import RouteDecisionEngine
from src.schemas import RouteRequest


@dataclass(slots=True)
class BenchmarkCase:
    case_id: str
    user_question: str
    expected_need_type: str = ""
    expected_question_type: str = ""
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    metadata_filter: dict[str, Any] = field(default_factory=dict)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
    return rows


def load_cases(cases_path: Path, max_cases: int | None = None) -> list[BenchmarkCase]:
    if not cases_path.exists():
        raise FileNotFoundError(f"Case file not found: {cases_path}")
    rows = _read_jsonl(cases_path)
    cases = [
        BenchmarkCase(
            case_id=str(row.get("case_id", f"case-{idx+1}")),
            user_question=str(row.get("user_question", "")),
            expected_need_type=str(row.get("expected_need_type", "")),
            expected_question_type=str(row.get("expected_question_type", "")),
            expected_chunk_ids=[str(x) for x in row.get("expected_chunk_ids", [])],
            expected_keywords=[str(x) for x in row.get("expected_keywords", [])],
            metadata_filter=dict(row.get("metadata_filter", {}) or {}),
        )
        for idx, row in enumerate(rows)
    ]
    if max_cases and max_cases > 0:
        return cases[:max_cases]
    return cases


def evaluate_routing(cases: list[BenchmarkCase], route_engine: RouteDecisionEngine) -> dict[str, Any]:
    need_total = 0
    need_correct = 0
    qtype_total = 0
    qtype_correct = 0
    confidence_list: list[float] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        request = RouteRequest(user_question=case.user_question)
        decision = route_engine.route(request)
        confidence_list.append(float(decision.confidence))

        row = {
            "case_id": case.case_id,
            "pred_need_type": decision.need_type,
            "pred_question_type": decision.question_type,
            "confidence": decision.confidence,
            "fallback_needed": decision.fallback_needed,
        }

        if case.expected_need_type:
            need_total += 1
            ok = decision.need_type == case.expected_need_type
            need_correct += int(ok)
            row["need_correct"] = ok

        if case.expected_question_type:
            qtype_total += 1
            ok = decision.question_type == case.expected_question_type
            qtype_correct += int(ok)
            row["question_type_correct"] = ok

        details.append(row)

    need_acc = (need_correct / need_total) if need_total else 0.0
    qtype_acc = (qtype_correct / qtype_total) if qtype_total else 0.0
    return {
        "summary": {
            "need_type_total": need_total,
            "need_type_correct": need_correct,
            "need_type_accuracy": round(need_acc, 6),
            "question_type_total": qtype_total,
            "question_type_correct": qtype_correct,
            "question_type_accuracy": round(qtype_acc, 6),
            "avg_confidence": round(mean(confidence_list), 6) if confidence_list else 0.0,
        },
        "details": details,
    }


def _is_relevant(hit: dict[str, Any], case: BenchmarkCase) -> bool:
    chunk_id = str(hit.get("chunk_id", ""))
    text = str(hit.get("text", "")).lower()

    if case.expected_chunk_ids and chunk_id in case.expected_chunk_ids:
        return True
    if case.expected_keywords:
        return any(keyword.lower() in text for keyword in case.expected_keywords)
    return False


def evaluate_retrieval(
    cases: list[BenchmarkCase],
    retriever: Retriever,
    top_k: int = 5,
    threshold: float = 0.0,
) -> dict[str, Any]:
    eval_cases = [case for case in cases if case.expected_chunk_ids or case.expected_keywords]
    if not eval_cases:
        return {"summary": {}, "details": []}

    p1_values: list[float] = []
    p3_values: list[float] = []
    p5_values: list[float] = []
    recall_flags: list[int] = []
    details: list[dict[str, Any]] = []

    for case in eval_cases:
        hits = retriever.retrieve(
            query=case.user_question,
            top_k=max(5, top_k),
            threshold=threshold,
            metadata_filter=case.metadata_filter or None,
        )
        relevance = [_is_relevant(hit, case) for hit in hits]

        def precision_at(k: int) -> float:
            if k <= 0:
                return 0.0
            rel = relevance[:k]
            if not rel:
                return 0.0
            return sum(1 for x in rel if x) / k

        p1 = precision_at(1)
        p3 = precision_at(3)
        p5 = precision_at(5)
        recall = 1 if any(relevance) else 0

        p1_values.append(p1)
        p3_values.append(p3)
        p5_values.append(p5)
        recall_flags.append(recall)

        details.append(
            {
                "case_id": case.case_id,
                "p_at_1": round(p1, 6),
                "p_at_3": round(p3, 6),
                "p_at_5": round(p5, 6),
                "recalled": bool(recall),
                "hit_count": len(hits),
            }
        )

    p1_avg = mean(p1_values) if p1_values else 0.0
    p3_avg = mean(p3_values) if p3_values else 0.0
    p5_avg = mean(p5_values) if p5_values else 0.0
    recall = (sum(recall_flags) / len(recall_flags)) if recall_flags else 0.0
    mis_match_rate = 1.0 - p1_avg

    return {
        "summary": {
            "cases": len(eval_cases),
            "retrieval_accuracy_proxy": round(p1_avg, 6),
            "retrieval_recall": round(recall, 6),
            "p_at_1": round(p1_avg, 6),
            "p_at_3": round(p3_avg, 6),
            "p_at_5": round(p5_avg, 6),
            "mis_match_rate": round(mis_match_rate, 6),
        },
        "details": details,
    }


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    default_cases = Path(__file__).resolve().parent / "cases" / "sample_cases.jsonl"
    default_output = settings.log_dir / "offline_benchmark.json"

    parser = argparse.ArgumentParser(description="Run offline benchmark for routing/retrieval.")
    parser.add_argument("--cases", type=Path, default=default_cases)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--skip-routing", action="store_true")
    parser.add_argument("--skip-retrieval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    cases = load_cases(args.cases, max_cases=args.max_cases)

    output: dict[str, Any] = {
        "meta": {
            "timestamp": int(time.time() * 1000),
            "case_file": str(args.cases),
            "case_count": len(cases),
        }
    }

    if not args.skip_routing:
        route_engine = RouteDecisionEngine()
        output["routing"] = evaluate_routing(cases, route_engine)
    if not args.skip_retrieval:
        retriever = Retriever()
        output["retrieval"] = evaluate_retrieval(cases, retriever, top_k=args.top_k, threshold=args.threshold)

    output["meta"]["elapsed_seconds"] = round(time.time() - started, 3)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
