from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.retrieval.retriever import Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH_DEFAULT = PROJECT_ROOT / "data" / "high_quality_samples.json"


def _normalize_eval_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _answer_match(answer_text: str, hit_text: str) -> bool:
    answer = _normalize_eval_text(answer_text)
    content = _normalize_eval_text(hit_text)
    if not answer or not content:
        return False
    if answer in content:
        return True
    answer_tokens = [token for token in re.split(r"[^a-z0-9\u4e00-\u9fff]+", answer) if token]
    if not answer_tokens:
        return False
    matched = sum(1 for token in answer_tokens if token in content)
    return matched / max(1, len(answer_tokens)) >= 0.8


def _extract_block(text: str, label: str, end_labels: list[str]) -> str:
    source = str(text or "")
    start_match = re.search(rf"(?im)^{re.escape(label)}\s*:\s*", source)
    if not start_match:
        return ""
    start = start_match.end()
    end = len(source)
    for end_label in end_labels:
        m = re.search(rf"(?im)^{re.escape(end_label)}\s*:\s*", source[start:])
        if m:
            end = min(end, start + m.start())
    return source[start:end].strip()


def _parse_parent_doc(text: str) -> dict[str, str]:
    question = _extract_block(
        text,
        "Question",
        ["Choices", "Context", "AnswerIndex", "Answer", "Hint", "Lecture", "Solution"],
    )
    choices_block = _extract_block(text, "Choices", ["AnswerIndex", "Answer", "Hint", "Lecture", "Solution"])
    context = _extract_block(text, "Context", ["Answer", "Hint", "Lecture", "Solution"])
    answer = _extract_block(text, "Answer", ["Hint", "Lecture", "Solution"])
    return {
        "question": question,
        "choices_block": choices_block,
        "context": context,
        "answer": answer,
    }


def _build_input(question: str, choices_block: str) -> str:
    q = re.sub(r"\s+", " ", question).strip()
    if not choices_block:
        return q
    choices = [line.strip() for line in choices_block.splitlines() if line.strip()]
    choices = choices[:6]
    compact_choices = " ".join(choices)
    return f"{q} {compact_choices}".strip()


def _build_query_for_eval(qtype: str, input_text: str, context: str) -> str:
    if qtype != "reasoning_reading":
        return input_text
    context_line = re.sub(r"\s+", " ", context).strip()
    if not context_line:
        return input_text
    return f"{input_text}\nContext: {context_line[:600]}".strip()


def _task_filter_for_qtype(qtype: str) -> dict[str, Any]:
    if qtype == "multiple_choice":
        return {"task": "closed choice"}
    if qtype == "binary":
        return {"task": {"$in": ["yes or no", "true-or false"]}}
    return {"task": {"$in": ["Reasoning Question", "问答类", "question answering"]}}


def _task_name_for_qtype(qtype: str) -> str:
    if qtype == "multiple_choice":
        return "closed choice"
    if qtype == "binary":
        return "yes or no"
    return "Reasoning Question"


def _min_score_for_qtype(qtype: str) -> float:
    if qtype == "reasoning_reading":
        return 0.45
    return 0.55


def build_high_quality_samples(
    *,
    retriever: Retriever,
    limit_per_type: int = 5,
    batch_size: int = 30,
    max_scan_per_type: int = 240,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if retriever.hierarchical_indexer is None:
        raise RuntimeError("Hierarchical index is not available; cannot build high-quality samples.")
    parent_collection = retriever.hierarchical_indexer.parent_collection

    qtypes = ("multiple_choice", "binary", "reasoning_reading")
    out: dict[str, list[dict[str, Any]]] = {key: [] for key in qtypes}
    stats: dict[str, Any] = {}

    for qtype in qtypes:
        accepted: list[dict[str, Any]] = []
        scanned = 0
        offset = 0
        min_score = _min_score_for_qtype(qtype)

        while len(accepted) < limit_per_type and scanned < max_scan_per_type:
            rows = parent_collection.get(
                where=_task_filter_for_qtype(qtype),
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids = rows.get("ids", []) or []
            docs = rows.get("documents", []) or []
            metas = rows.get("metadatas", []) or []
            if not ids:
                break

            for parent_id, doc, meta in zip(ids, docs, metas):
                if len(accepted) >= limit_per_type or scanned >= max_scan_per_type:
                    break
                scanned += 1
                parsed = _parse_parent_doc(str(doc or ""))
                question = parsed["question"]
                if not question:
                    continue
                input_text = _build_input(question, parsed["choices_block"])
                context = parsed["context"]
                answer_text = parsed["answer"]
                task_name = str((meta or {}).get("task", "") or _task_name_for_qtype(qtype))

                query_text = _build_query_for_eval(qtype, input_text, context)
                result = retriever.retrieve_with_policy(
                    query=query_text,
                    top_k=5,
                    threshold=0.0,
                    intent="solve_question_rag",
                    need_type="need1",
                    question_type=qtype,
                    rewritten_question=query_text,
                    context_data={},
                    task=task_name,
                )
                hits = result.get("hits", []) if isinstance(result.get("hits"), list) else []
                top1_text = str(hits[0].get("text", "")) if hits else ""
                policy = result.get("policy", {}) if isinstance(result.get("policy"), dict) else {}
                max_score = float(max((float(item.get("score", 0.0)) for item in hits), default=0.0))
                top1_match = _answer_match(answer_text, top1_text)
                action = str(policy.get("action", "")).strip()

                top1_parent_id = str(hits[0].get("parent_id", "")) if hits else ""
                same_parent = bool(top1_parent_id and top1_parent_id == str(parent_id))
                if not (hits and top1_match and same_parent and action == "answer" and max_score >= min_score):
                    continue

                row = {
                    "question_type": qtype,
                    "input": input_text,
                    "context": context,
                    "answer": answer_text,
                    "task": str((meta or {}).get("task", "") or task_name).strip(),
                    "grade": str((meta or {}).get("grade", "")).strip(),
                    "subject": str((meta or {}).get("subject", "")).strip(),
                    "topic": str((meta or {}).get("topic", "")).strip(),
                    "category": str((meta or {}).get("category", "")).strip(),
                    "expected_pipeline": "RAG_SOLVE",
                    "should_route_intent": "solve_question_rag",
                    "history": [],
                    "source_ref": {
                        "dataset": str((meta or {}).get("source_dataset", "")),
                        "split": str((meta or {}).get("source_split", "")),
                        "record_id": str((meta or {}).get("record_id", "")),
                        "parent_id": str(parent_id),
                    },
                    "quality": {
                        "max_score": round(max_score, 4),
                        "top1_match": True,
                        "policy_action": action,
                    },
                }
                accepted.append(row)

            offset += len(ids)

        out[qtype] = accepted
        stats[qtype] = {
            "accepted": len(accepted),
            "scanned": scanned,
            "max_scan_per_type": max_scan_per_type,
            "min_score": min_score,
        }

    return out, stats


def _build_prompt_examples(samples: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for qtype in ("multiple_choice", "binary", "reasoning_reading"):
        rows = samples.get(qtype, [])
        if not rows:
            continue
        row = rows[0]
        out.append(
            {
                "input": row.get("input", ""),
                "history": [],
                "question_type": qtype,
                "expected_pipeline": "RAG_SOLVE",
                "should_route_intent": "solve_question_rag",
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build high-quality data samples for /data/view.")
    parser.add_argument("--limit-per-type", type=int, default=5, help="Number of accepted rows per question type.")
    parser.add_argument("--batch-size", type=int, default=30, help="Batch size when scanning parent collection.")
    parser.add_argument(
        "--max-scan-per-type",
        type=int,
        default=240,
        help="Upper bound of scanned candidates per question type.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH_DEFAULT,
        help="Output JSON path.",
    )
    args = parser.parse_args()

    retriever = Retriever()
    samples, scan_stats = build_high_quality_samples(
        retriever=retriever,
        limit_per_type=max(1, int(args.limit_per_type)),
        batch_size=max(1, int(args.batch_size)),
        max_scan_per_type=max(1, int(args.max_scan_per_type)),
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "question_type_samples": samples,
        "prompt_examples": _build_prompt_examples(samples),
        "scan_stats": scan_stats,
    }

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": str(output_path), "scan_stats": scan_stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
