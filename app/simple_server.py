from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

try:
    import psutil
except Exception:  # pragma: no cover - optional runtime dependency
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_runtime_dirs, get_settings, setup_logging
from src.context import ContextStore
from src.eval.web_eval_data import (
    PROMPT_EXAMPLES,
    ROUTE_EVAL_DATASET,
    get_rag_eval_dataset,
)
from src.graph import GraphNodes, GraphRunner
from src.retrieval.retriever import Retriever
from src.routing import RouteDecisionEngine
from src.schemas import ContextTurnRecord, RouteRequest

HISTORY_ROUTE_PATTERN = re.compile(r"^/session/([^/]+)/history$")
RESET_ROUTE_PATTERN = re.compile(r"^/session/([^/]+)/reset$")
EVAL_JOB_ROUTE_PATTERN = re.compile(r"^/evaluate/job/([^/]+)$")
EVAL_JOB_CANCEL_ROUTE_PATTERN = re.compile(r"^/evaluate/job/([^/]+)/cancel$")
EVAL_JOB_CANCELLED_ERROR = "eval job cancelled by user"
DATA_VIEW_SAMPLES_LOCK = threading.Lock()
DATA_VIEW_SAMPLES_CACHE: dict[str, Any] | None = None
HIGH_QUALITY_SAMPLES_PATH = PROJECT_ROOT / "data" / "high_quality_samples.json"

INTENT_LABELS = {
    "solve_question_rag": "\u68c0\u7d22\u89e3\u9898",
    "follow_up_with_coreference": "\u4ee3\u6307\u8ffd\u95ee",
    "generate_question_rag": "\u68c0\u7d22\u51fa\u9898",
    "other": "\u5176\u4ed6",
    "unknown": "\u672a\u77e5",
}
QUESTION_TYPE_LABELS = {
    "multiple_choice": "\u9009\u62e9\u9898",
    "binary": "\u662f\u975e\u9898",
    "yes_no": "Yes/No",
    "true_false": "True/False",
    "reasoning_reading": "\u63a8\u7406\u9898",
    "other": "\u5176\u4ed6",
    "unknown": "\u672a\u77e5",
}
PIPELINE_LABELS = {
    "RAG_SOLVE": "RAG\u68c0\u7d22\u89e3\u9898",
    "CTX_REWRITE": "\u4ee3\u6307\u91cd\u5199\u540e\u68c0\u7d22",
    "RAG_GENERATE": "RAG\u68c0\u7d22\u51fa\u9898",
    "FALLBACK": "\u515c\u5e95\u6d41\u7a0b",
}


@dataclass(slots=True)
class Runtime:
    settings: Any
    context_store: ContextStore
    graph_runner: GraphRunner
    route_engine: RouteDecisionEngine
    retriever: Retriever
    static_dir: Path


def _build_runtime() -> Runtime:
    settings = get_settings()
    ensure_runtime_dirs(settings)
    setup_logging()
    context_store = ContextStore()
    # Per user requirement: do not keep previous chat/eval context after restart.
    context_store.reset_all()
    route_engine = RouteDecisionEngine()
    retriever = Retriever()
    graph_runner = GraphRunner(
        nodes=GraphNodes(
            route_engine=route_engine,
            context_store=context_store,
            retriever=retriever,
        )
    )
    static_dir = Path(__file__).resolve().parent / "static"
    return Runtime(
        settings=settings,
        context_store=context_store,
        graph_runner=graph_runner,
        route_engine=route_engine,
        retriever=retriever,
        static_dir=static_dir,
    )


RUNTIME = _build_runtime()
SERVER_BOOT_ID = f"boot-{uuid.uuid4().hex[:12]}"
SERVER_BOOT_TS_MS = int(time.time() * 1000)
EVAL_JOB_LOCK = threading.Lock()
EVAL_JOBS: dict[str, dict[str, Any]] = {}


def _pipeline_from_intent(intent: str) -> str:
    if intent == "solve_question_rag":
        return "RAG_SOLVE"
    if intent == "follow_up_with_coreference":
        return "CTX_REWRITE"
    if intent == "generate_question_rag":
        return "RAG_GENERATE"
    return "FALLBACK"


ProgressCallback = Callable[[int, int, str], None]


def _run_with_timeout(
    fn: Callable[[], Any],
    *,
    timeout_seconds: float,
    timeout_message: str,
) -> Any:
    payload: dict[str, Any] = {"done": False, "result": None, "error": None}

    def _worker() -> None:
        try:
            payload["result"] = fn()
        except Exception as exc:  # noqa: BLE001
            payload["error"] = exc
        finally:
            payload["done"] = True

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=max(0.1, float(timeout_seconds)))
    if not payload["done"]:
        raise TimeoutError(timeout_message)
    if payload["error"] is not None:
        raise payload["error"]
    return payload["result"]


def _parse_rag_dataset_count(payload: dict[str, Any]) -> int | None:
    raw = payload.get("dataset_count")
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("dataset_count must be a positive integer") from exc
    if value <= 0:
        raise ValueError("dataset_count must be a positive integer")
    return value


def _parse_bool_flag(raw: Any, *, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return raw != 0
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in {"1", "true", "yes", "y", "on"}:
            return True
        if value in {"0", "false", "no", "n", "off"}:
            return False
    return default


def _parse_rag_eval_question_types(payload: dict[str, Any]) -> list[str] | None:
    enabled = _parse_bool_flag(payload.get("fixed_qtypes_enabled"), default=False)
    if not enabled:
        return None

    raw = payload.get("fixed_qtypes")
    if raw is None:
        raise ValueError("fixed_qtypes is required when fixed_qtypes_enabled=true")

    if isinstance(raw, str):
        candidates = [item.strip() for item in raw.split(",")]
    elif isinstance(raw, list):
        candidates = [str(item or "").strip() for item in raw]
    else:
        raise ValueError("fixed_qtypes must be a string list or comma-separated string")

    valid = {"multiple_choice", "binary", "reasoning_reading"}
    picked: list[str] = []
    for item in candidates:
        if not item:
            continue
        if item not in valid:
            raise ValueError(f"fixed_qtypes contains unsupported type: {item}")
        if item not in picked:
            picked.append(item)

    if not picked:
        raise ValueError("fixed_qtypes must contain at least one question type")
    return picked


def _select_rag_eval_dataset(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int | None, list[str] | None]:
    full_dataset = list(get_rag_eval_dataset(target_per_type=200))
    selected_qtypes = _parse_rag_eval_question_types(payload)
    if selected_qtypes:
        allowed = set(selected_qtypes)
        full_dataset = [
            row
            for row in full_dataset
            if str(row.get("gold_question_type", "")).strip() in allowed
        ]
    requested = _parse_rag_dataset_count(payload)
    if requested is None:
        return full_dataset, None, selected_qtypes
    return full_dataset[: min(requested, len(full_dataset))], requested, selected_qtypes


def _new_eval_job(eval_type: str, total: int) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)
    return {
        "job_id": f"eval-{uuid.uuid4().hex[:12]}",
        "eval_type": eval_type,
        "status": "running",
        "created_at_ms": now_ms,
        "updated_at_ms": now_ms,
        "dataset_total": total,
        "progress": {
            "processed": 0,
            "total": total,
            "percent": 0.0 if total else 100.0,
            "current_id": "",
        },
        "result": None,
        "error": "",
        "cancel_requested": False,
    }


def _save_eval_job(job: dict[str, Any]) -> None:
    with EVAL_JOB_LOCK:
        EVAL_JOBS[str(job["job_id"])] = job


def _set_eval_job_progress(job_id: str, processed: int, total: int, current_id: str = "") -> None:
    with EVAL_JOB_LOCK:
        job = EVAL_JOBS.get(job_id)
        if not job:
            return
        safe_total = max(0, int(total))
        safe_processed = max(0, min(int(processed), safe_total if safe_total else int(processed)))
        job["updated_at_ms"] = int(time.time() * 1000)
        job["dataset_total"] = safe_total
        job["progress"] = {
            "processed": safe_processed,
            "total": safe_total,
            "percent": round((safe_processed / safe_total) * 100.0, 2) if safe_total else 100.0,
            "current_id": current_id,
        }


def _complete_eval_job(job_id: str, result: dict[str, Any]) -> None:
    with EVAL_JOB_LOCK:
        job = EVAL_JOBS.get(job_id)
        if not job:
            return
        total = int(job.get("dataset_total", 0) or 0)
        job["status"] = "completed"
        job["updated_at_ms"] = int(time.time() * 1000)
        job["progress"] = {
            "processed": total,
            "total": total,
            "percent": 100.0 if total else 100.0,
            "current_id": "",
        }
        job["result"] = result
        job["error"] = ""


def _fail_eval_job(job_id: str, error: str) -> None:
    with EVAL_JOB_LOCK:
        job = EVAL_JOBS.get(job_id)
        if not job:
            return
        job["status"] = "failed"
        job["updated_at_ms"] = int(time.time() * 1000)
        job["error"] = error


def _cancel_eval_job(job_id: str) -> dict[str, Any] | None:
    with EVAL_JOB_LOCK:
        job = EVAL_JOBS.get(job_id)
        if not job:
            return None
        job["cancel_requested"] = True
        job["updated_at_ms"] = int(time.time() * 1000)
        if str(job.get("status", "")) == "running":
            job["status"] = "cancelled"
            job["error"] = EVAL_JOB_CANCELLED_ERROR
        return {
            "job_id": job["job_id"],
            "eval_type": job["eval_type"],
            "status": job["status"],
            "dataset_total": job["dataset_total"],
            "progress": dict(job.get("progress", {})),
            "error": job.get("error", ""),
        }


def _is_eval_job_cancel_requested(job_id: str) -> bool:
    with EVAL_JOB_LOCK:
        job = EVAL_JOBS.get(job_id)
        if not job:
            return False
        return bool(job.get("cancel_requested", False))


def _get_eval_job(job_id: str) -> dict[str, Any] | None:
    with EVAL_JOB_LOCK:
        job = EVAL_JOBS.get(job_id)
        if not job:
            return None
        return {
            "job_id": job["job_id"],
            "eval_type": job["eval_type"],
            "status": job["status"],
            "created_at_ms": job["created_at_ms"],
            "updated_at_ms": job["updated_at_ms"],
            "dataset_total": job["dataset_total"],
            "progress": dict(job.get("progress", {})),
            "result": job.get("result"),
            "error": job.get("error", ""),
            "cancel_requested": bool(job.get("cancel_requested", False)),
        }


def _run_eval_job(runtime: Runtime, job_id: str, eval_type: str, payload: dict[str, Any]) -> None:
    def progress_cb(processed: int, total: int, current_id: str) -> None:
        if _is_eval_job_cancel_requested(job_id):
            raise RuntimeError(EVAL_JOB_CANCELLED_ERROR)
        _set_eval_job_progress(job_id, processed=processed, total=total, current_id=current_id)

    try:
        if _is_eval_job_cancel_requested(job_id):
            raise RuntimeError(EVAL_JOB_CANCELLED_ERROR)
        if eval_type == "route":
            result = _evaluate_route(runtime, payload, progress_cb=progress_cb)
        elif eval_type == "rag":
            result = _evaluate_rag(runtime, payload, progress_cb=progress_cb)
        else:
            raise ValueError(f"unsupported eval type: {eval_type}")
        if _is_eval_job_cancel_requested(job_id):
            _cancel_eval_job(job_id)
            return
        _complete_eval_job(job_id, result)
    except Exception as exc:  # noqa: BLE001
        if str(exc) == EVAL_JOB_CANCELLED_ERROR:
            _cancel_eval_job(job_id)
            return
        _fail_eval_job(job_id, str(exc))


def _start_eval_job(runtime: Runtime, eval_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    if eval_type == "route":
        total = len(ROUTE_EVAL_DATASET)
    elif eval_type == "rag":
        dataset, _, _ = _select_rag_eval_dataset(payload)
        total = len(dataset)
    else:
        raise ValueError(f"unsupported eval type: {eval_type}")

    job = _new_eval_job(eval_type=eval_type, total=total)
    _save_eval_job(job)
    thread = threading.Thread(
        target=_run_eval_job,
        args=(runtime, str(job["job_id"]), eval_type, dict(payload)),
        daemon=True,
    )
    thread.start()
    return {
        "job_id": job["job_id"],
        "eval_type": eval_type,
        "status": "running",
        "dataset_total": total,
        "progress": job["progress"],
    }


def _parse_history_lines(history_lines: list[str]) -> list[dict[str, str]]:
    rounds: list[dict[str, str]] = []
    pending_user = ""
    pending_assistant = ""
    for raw_line in history_lines:
        line = str(raw_line or "").strip()
        if not line:
            continue
        if line.startswith("用户:"):
            if pending_user or pending_assistant:
                rounds.append(
                    {
                        "user_question": pending_user,
                        "system_response": pending_assistant,
                    }
                )
                pending_assistant = ""
            pending_user = line.removeprefix("用户:").strip()
            continue
        if line.startswith("助手:"):
            pending_assistant = line.removeprefix("助手:").strip()
            continue
    if pending_user or pending_assistant:
        rounds.append(
            {
                "user_question": pending_user,
                "system_response": pending_assistant,
            }
        )
    return rounds


def _seed_history(runtime: Runtime, session_id: str, history_lines: list[str]) -> None:
    rounds = _parse_history_lines(history_lines)
    if not rounds:
        return
    now_ms = int(time.time() * 1000)
    for idx, row in enumerate(rounds, start=1):
        record = ContextTurnRecord(
            session_id=session_id,
            round_num=idx,
            timestamp_ms=now_ms + idx,
            user_question=row.get("user_question", ""),
            system_response=row.get("system_response", ""),
            need_type="seed_history",
            question_type="other",
            question=row.get("user_question", ""),
            metadata={"seeded": True},
        )
        runtime.context_store.save_turn(record)


def _build_route_request(user_input: str, history_lines: list[str]) -> RouteRequest:
    rounds = _parse_history_lines(history_lines)
    last = rounds[-1] if rounds else {}
    return RouteRequest(
        user_question=user_input,
        last_user_question=last.get("user_question", ""),
        last_assistant_answer=last.get("system_response", ""),
        recent_rounds=rounds,
    )


def _max_score(retrieval: dict[str, Any]) -> float:
    hits = retrieval.get("hits", []) if isinstance(retrieval, dict) else []
    if not isinstance(hits, list):
        return 0.0
    return round(max((float(item.get("score", 0.0)) for item in hits if isinstance(item, dict)), default=0.0), 4)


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


def _build_eval_retrieval_query(item: dict[str, Any], gold_qtype: str) -> str:
    question = str(item.get("input", "") or "").strip()
    if gold_qtype != "reasoning_reading":
        return question
    context = re.sub(r"\s+", " ", str(item.get("context", "") or "").strip())
    if not context:
        return question
    # Keep query bounded to avoid overly long retrieval latency while still using context signal.
    return f"{question}\nContext: {context[:600]}".strip()


def _load_high_quality_samples_from_disk() -> dict[str, Any] | None:
    file_path = HIGH_QUALITY_SAMPLES_PATH
    if not file_path.exists():
        return None
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None

    samples_raw = raw.get("question_type_samples", {})
    prompt_raw = raw.get("prompt_examples", [])
    if not isinstance(samples_raw, dict):
        samples_raw = {}
    if not isinstance(prompt_raw, list):
        prompt_raw = []

    normalized_samples: dict[str, list[dict[str, Any]]] = {}
    for key in ("multiple_choice", "binary", "reasoning_reading"):
        values = samples_raw.get(key, [])
        if not isinstance(values, list):
            values = []
        normalized_samples[key] = [
            _sanitize_question_type_sample(item, key)
            for item in values
            if isinstance(item, dict)
        ]
    normalized_prompt_examples = [
        _sanitize_prompt_example(item)
        for item in prompt_raw
        if isinstance(item, dict)
    ]
    return {
        "question_type_samples": normalized_samples,
        "prompt_examples": normalized_prompt_examples,
        "generated_at": raw.get("generated_at", ""),
        "scan_stats": raw.get("scan_stats", {}),
    }


def _sanitize_question_type_sample(row: dict[str, Any], qtype: str) -> dict[str, Any]:
    answer = str(row.get("answer", "") or row.get("answer_text", "")).strip()
    context = str(row.get("context", "")).strip()
    return {
        "question_type": qtype,
        "input": str(row.get("input", "")).strip(),
        "context": context,
        "answer": answer,
        "task": str(row.get("task", "")).strip(),
        "grade": str(row.get("grade", "")).strip(),
        "subject": str(row.get("subject", "")).strip(),
        "topic": str(row.get("topic", "")).strip(),
        "category": str(row.get("category", "")).strip(),
        "expected_pipeline": "RAG_SOLVE",
        "should_route_intent": "solve_question_rag",
    }


def _sanitize_prompt_example(row: dict[str, Any]) -> dict[str, Any]:
    history = row.get("history", [])
    if not isinstance(history, list):
        history = []
    return {
        "input": str(row.get("input", "")).strip(),
        "history": history,
        "question_type": str(row.get("gold_question_type", row.get("question_type", ""))).strip(),
        "expected_pipeline": str(row.get("expected_pipeline", "RAG_SOLVE")).strip() or "RAG_SOLVE",
        "should_route_intent": str(row.get("gold_intent", row.get("should_route_intent", "solve_question_rag"))).strip()
        or "solve_question_rag",
    }


def _get_data_view_payload(runtime: Runtime) -> dict[str, Any]:
    _ = runtime
    global DATA_VIEW_SAMPLES_CACHE
    with DATA_VIEW_SAMPLES_LOCK:
        if DATA_VIEW_SAMPLES_CACHE is not None:
            return DATA_VIEW_SAMPLES_CACHE

        loaded = _load_high_quality_samples_from_disk()
        if loaded is None:
            high_samples = {"multiple_choice": [], "binary": [], "reasoning_reading": []}
            prompt_examples = [_sanitize_prompt_example(item) for item in PROMPT_EXAMPLES if isinstance(item, dict)]
            generated_at = ""
            scan_stats: dict[str, Any] = {}
        else:
            high_samples = loaded["question_type_samples"]
            prompt_examples = loaded["prompt_examples"] or [
                _sanitize_prompt_example(item) for item in PROMPT_EXAMPLES if isinstance(item, dict)
            ]
            generated_at = str(loaded.get("generated_at", "") or "")
            scan_stats = dict(loaded.get("scan_stats", {}) or {})

        rag_sample_distribution = {key: len(values) for key, values in high_samples.items()}
        rag_eval_dataset = list(get_rag_eval_dataset(target_per_type=200))
        rag_eval_distribution = {
            "multiple_choice": 0,
            "binary": 0,
            "reasoning_reading": 0,
        }
        for row in rag_eval_dataset:
            qtype = str(row.get("gold_question_type", "")).strip()
            if qtype in rag_eval_distribution:
                rag_eval_distribution[qtype] += 1
        payload = {
            "question_type_samples": high_samples,
            "prompt_examples": prompt_examples,
            "route_eval_dataset": ROUTE_EVAL_DATASET,
            "route_eval_dataset_total": len(ROUTE_EVAL_DATASET),
            "rag_eval_dataset_total": len(rag_eval_dataset),
            "rag_eval_question_type_distribution": rag_eval_distribution,
            "data_view_sample_total": sum(rag_sample_distribution.values()),
            "sample_source": "high_quality_samples_file" if loaded is not None else "fallback_empty",
            "samples_generated_at": generated_at,
            "scan_stats": scan_stats,
        }
        DATA_VIEW_SAMPLES_CACHE = payload
        return payload


def _build_route_flow(state: dict[str, Any]) -> list[str]:
    route = state.get("route", {}) if isinstance(state.get("route"), dict) else {}
    rewrite = state.get("rewrite_result", {}) if isinstance(state.get("rewrite_result"), dict) else {}
    retrieval = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
    inference = state.get("inference", {}) if isinstance(state.get("inference"), dict) else {}
    timing = state.get("timing", {}) if isinstance(state.get("timing"), dict) else {}
    milestones = timing.get("milestones_ms", {}) if isinstance(timing.get("milestones_ms"), dict) else {}

    intent = str(state.get("intent", route.get("intent", "unknown")))
    question_type = str(state.get("question_type", route.get("question_type", "unknown")))
    rewritten = str(state.get("rewritten_question", route.get("rewritten_query", "")))
    hits = retrieval.get("hits", []) if isinstance(retrieval.get("hits"), list) else []

    flow = [
        f"1) \u9700\u6c42\u5224\u65ad\uff1a{INTENT_LABELS.get(intent, intent)}\uff08pipeline={_pipeline_from_intent(intent)}\uff09",
        f"2) \u9898\u578b\u5224\u65ad\uff1a{QUESTION_TYPE_LABELS.get(question_type, question_type)}",
        f"3) \u63d0\u95ee\u91cd\u5199\u540e\u63d0\u95ee\u4e3a\uff1a{rewritten or state.get('user_question', '')}",
        f"4) RAG\u68c0\u7d22\uff1a\u547d\u4e2d {len(hits)} \u6761\uff0c\u6700\u9ad8\u5206 {_max_score(retrieval)}",
        f"5) \u6a21\u578b\u63a8\u7406\uff1acode={inference.get('code', 'N/A')}\uff0cmessage={inference.get('message', '')}",
        (
            "6) \u8017\u65f6\uff1a"
            f"\u8def\u7531 {milestones.get('time_to_route_ms')} ms\uff0c"
            f"RAG {milestones.get('time_to_retrieval_ms')} ms\uff0c"
            f"\u63a8\u7406 {inference.get('elapsed_ms')} ms\uff0c"
            f"\u603b\u8ba1 {milestones.get('total_turn_elapsed_ms')} ms"
        ),
    ]
    if rewrite.get("requires_clarification"):
        flow.append(f"7) \u91cd\u5199\u6f84\u6e05\uff1a{rewrite.get('clarification_prompt', '')}")
    return flow


def _extract_question_only(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    q_match = re.search(
        r"question\s*:\s*([\s\S]*?)(?:\n|$|choices?\s*:|answer\s*:|hint\s*:|lecture\s*:|solution\s*:)",
        text,
        flags=re.IGNORECASE,
    )
    if q_match and q_match.group(1):
        return q_match.group(1).strip()
    zh_match = re.search(
        r"题目\s*[:：]\s*([\s\S]*?)(?:\n|$|选项\s*[:：]|答案\s*[:：]|解析\s*[:：]|提示\s*[:：])",
        text,
        flags=re.IGNORECASE,
    )
    if zh_match and zh_match.group(1):
        return zh_match.group(1).strip()
    inline = re.split(
        r"choices?\s*:|answerindex\s*:|answer\s*:|hint\s*:|lecture\s*:|solution\s*:|选项\s*[:：]|答案\s*[:：]|解析\s*[:：]|提示\s*[:：]",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    return re.sub(r"^(question|题目)\s*[:：]\s*", "", inline, flags=re.IGNORECASE).strip()


def _build_assistant_display_text(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("角色：廖老师（科学问答）")
    lines.append(f"最终回答：{payload.get('final_response', '')}")
    lines.append("")
    lines.append("系统状态：")
    route_flow = payload.get("route_flow", [])
    if isinstance(route_flow, list):
        for row in route_flow:
            lines.append(str(row))
    retrieval = payload.get("retrieval", {}) if isinstance(payload.get("retrieval"), dict) else {}
    retrieval_mode = str(retrieval.get("mode", "")).strip()
    if retrieval_mode:
        if retrieval_mode == "focused_parent_ids":
            lines.append("7) 检索模式：父块聚焦检索（按上下文标签）")
        else:
            lines.append(f"7) 检索模式：{retrieval_mode}")
    hits = retrieval.get("hits", []) if isinstance(retrieval.get("hits"), list) else []
    if hits:
        lines.append("")
        lines.append("RAG命中片段（前2条）：")
        for idx, hit in enumerate(hits[:2], start=1):
            if not isinstance(hit, dict):
                continue
            text = _extract_question_only(str(hit.get("text", "")))
            compact = re.sub(r"\s+", " ", text).strip()[:180]
            lines.append(f"{idx}. {compact}")
    return "\n".join(lines)


def _persist_assistant_display_text(runtime: Runtime, session_id: str, display_text: str) -> None:
    if not session_id or not display_text:
        return
    try:
        rows = runtime.context_store.get_session_turns(session_id)
        if not rows:
            return
        latest = rows[-1]
        metadata = dict(latest.metadata or {})
        metadata["assistant_display_text"] = display_text
        latest.metadata = metadata
        runtime.context_store.update_turn(latest)
    except Exception:
        return


def _chat_turn(runtime: Runtime, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    user_question = str(payload.get("user_question", "") or "").strip()
    if not user_question:
        return HTTPStatus.BAD_REQUEST, {"error": "user_question is required"}

    session_id = str(payload.get("session_id", "") or "").strip() or f"session-{uuid.uuid4().hex[:12]}"
    started = time.perf_counter()
    try:
        turn_timeout_seconds = max(10.0, float(runtime.settings.model_api_timeout_seconds) + 10.0)
        state = _run_with_timeout(
            lambda: runtime.graph_runner.run_turn(session_id=session_id, user_question=user_question),
            timeout_seconds=turn_timeout_seconds,
            timeout_message=f"chat turn timeout after {turn_timeout_seconds:.1f}s",
        )
    except TimeoutError as exc:
        return HTTPStatus.GATEWAY_TIMEOUT, {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"graph execution failed: {exc}"}
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    route = state.get("route", {}) if isinstance(state.get("route"), dict) else {}
    rewrite = state.get("rewrite_result", {}) if isinstance(state.get("rewrite_result"), dict) else {}
    retrieval = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
    inference = state.get("inference", {}) if isinstance(state.get("inference"), dict) else {}
    intent = str(state.get("intent", route.get("intent", "unknown")))
    question_type = str(state.get("question_type", route.get("question_type", "unknown")))
    pipeline = _pipeline_from_intent(intent)

    response_payload = {
        "session_id": session_id,
        "status": state.get("status", ""),
        "latency_ms": latency_ms,
        "intent": intent,
        "intent_label": INTENT_LABELS.get(intent, intent),
        "question_type": question_type,
        "question_type_label": QUESTION_TYPE_LABELS.get(question_type, question_type),
        "pipeline": pipeline,
        "pipeline_label": PIPELINE_LABELS.get(pipeline, pipeline),
        "rewritten_question": state.get("rewritten_question", ""),
        "final_response": state.get("final_response", ""),
        "trace": state.get("trace", []),
        "route_flow": _build_route_flow(state),
        "route": route,
        "rewrite": rewrite,
        "retrieval": retrieval,
        "inference": inference,
        "timing": state.get("timing", {}),
    }
    display_text = _build_assistant_display_text(response_payload)
    response_payload["assistant_display_text"] = display_text
    _persist_assistant_display_text(runtime, session_id, display_text)
    return HTTPStatus.OK, response_payload


def _evaluate_route(
    runtime: Runtime,
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    _ = payload
    dataset = ROUTE_EVAL_DATASET

    details: list[dict[str, Any]] = []
    q_ok = 0
    i_ok = 0
    joint_ok = 0
    started = time.perf_counter()
    total = len(dataset)
    if progress_cb is not None:
        progress_cb(0, total, "")

    for idx, item in enumerate(dataset, start=1):
        route_request = _build_route_request(item["input"], item.get("history", []))
        decision = runtime.route_engine.route(route_request)
        q_correct = decision.question_type == item["gold_question_type"]
        i_correct = decision.intent == item["gold_intent"]
        if q_correct:
            q_ok += 1
        if i_correct:
            i_ok += 1
        if q_correct and i_correct:
            joint_ok += 1
        details.append(
            {
                "id": item["id"],
                "input": item["input"],
                "gold_question_type": item["gold_question_type"],
                "pred_question_type": decision.question_type,
                "question_type_correct": q_correct,
                "gold_intent": item["gold_intent"],
                "pred_intent": decision.intent,
                "intent_correct": i_correct,
                "joint_correct": q_correct and i_correct,
                "confidence": decision.confidence,
                "reason": decision.reason,
            }
        )
        if progress_cb is not None:
            progress_cb(idx, total, str(item.get("id", "")))

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "total": total,
        "dataset_count": total,
        "elapsed_ms": elapsed_ms,
        "metrics": {
            "question_type_accuracy": round(q_ok / total, 4) if total else 0.0,
            "intent_accuracy": round(i_ok / total, 4) if total else 0.0,
            "joint_accuracy": round(joint_ok / total, 4) if total else 0.0,
        },
        "details": details,
    }


def _evaluate_rag(
    runtime: Runtime,
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    dataset, requested_count, selected_qtypes = _select_rag_eval_dataset(payload)

    details: list[dict[str, Any]] = []
    hit_turns = 0
    answerable_turns = 0
    score_sum = 0.0
    top1_match_turns = 0
    top3_match_turns = 0
    qtype_metrics_raw: dict[str, dict[str, float]] = {}
    task_metrics_raw: dict[str, dict[str, float]] = {}

    def _bucket(group: dict[str, dict[str, float]], name: str) -> dict[str, float]:
        key = str(name or "unknown")
        if key not in group:
            group[key] = {
                "count": 0.0,
                "hit_turns": 0.0,
                "answerable_turns": 0.0,
                "max_score_sum": 0.0,
                "top1_answer_match_turns": 0.0,
                "top3_answer_match_turns": 0.0,
            }
        return group[key]

    started = time.perf_counter()
    total = len(dataset)
    if progress_cb is not None:
        progress_cb(0, total, "")

    for idx, item in enumerate(dataset, start=1):
        gold_qtype = str(item.get("gold_question_type", "unknown"))
        query_text = _build_eval_retrieval_query(item, gold_qtype=gold_qtype)
        task_name = str(item.get("task", "") or "").strip()
        retrieval_timeout_seconds = max(8.0, float(runtime.settings.model_api_timeout_seconds))
        try:
            retrieval = _run_with_timeout(
                lambda: runtime.retriever.retrieve_with_policy(
                    query=query_text,
                    intent="solve_question_rag",
                    need_type="need1",
                    question_type=gold_qtype,
                    rewritten_question=query_text,
                    context_data={},
                    task=task_name,
                    top_k=5,
                    threshold=0.0,
                ),
                timeout_seconds=retrieval_timeout_seconds,
                timeout_message=f"rag retrieval timeout after {retrieval_timeout_seconds:.1f}s",
            )
            retrieval_timeout = False
        except TimeoutError:
            retrieval = {
                "hits": [],
                "policy": {"action": "reject", "reason": "timeout"},
                "timeout": True,
            }
            retrieval_timeout = True
        hits = retrieval.get("hits", []) if isinstance(retrieval.get("hits"), list) else []
        policy = retrieval.get("policy", {}) if isinstance(retrieval.get("policy"), dict) else {}
        max_score = _max_score(retrieval)
        answer_text = str(item.get("answer_text", "") or "")
        top1_text = str(hits[0].get("text", "")) if hits else ""
        top3_text = "\n".join(str(hit.get("text", "")) for hit in hits[:3])
        top1_match = _answer_match(answer_text, top1_text)
        top3_match = _answer_match(answer_text, top3_text)

        if hits:
            hit_turns += 1
        if str(policy.get("action", "")) in {"answer", "fallback"}:
            answerable_turns += 1
        score_sum += max_score
        if top1_match:
            top1_match_turns += 1
        if top3_match:
            top3_match_turns += 1

        for bucket_name, group in ((gold_qtype, qtype_metrics_raw), (task_name or "unknown", task_metrics_raw)):
            bucket = _bucket(group, bucket_name)
            bucket["count"] += 1
            bucket["hit_turns"] += 1 if hits else 0
            bucket["answerable_turns"] += 1 if str(policy.get("action", "")) in {"answer", "fallback"} else 0
            bucket["max_score_sum"] += max_score
            bucket["top1_answer_match_turns"] += 1 if top1_match else 0
            bucket["top3_answer_match_turns"] += 1 if top3_match else 0

        details.append(
            {
                "id": item["id"],
                "intent": "solve_question_rag",
                "gold_question_type": gold_qtype,
                "task": task_name,
                "query": query_text,
                "answer_text": answer_text,
                "hits_count": len(hits),
                "max_score": max_score,
                "policy_action": policy.get("action", ""),
                "top1_answer_match": top1_match,
                "top3_answer_match": top3_match,
                "routing_skipped": True,
                "retrieval_timeout": retrieval_timeout,
                "source_dataset": item.get("source_dataset", ""),
                "source_split": item.get("source_split", ""),
                "record_id": item.get("record_id", ""),
            }
        )
        if progress_cb is not None:
            progress_cb(idx, total, str(item.get("id", "")))

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

    def _finalize_group(raw_group: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, raw in raw_group.items():
            count = int(raw["count"])
            top1_rate = round(raw["top1_answer_match_turns"] / count, 4) if count else 0.0
            out[name] = {
                "count": count,
                "retrieval_hit_rate": round(raw["hit_turns"] / count, 4) if count else 0.0,
                "policy_answerable_rate": round(raw["answerable_turns"] / count, 4) if count else 0.0,
                "avg_max_score": round(raw["max_score_sum"] / count, 4) if count else 0.0,
                "top1_answer_match_rate": top1_rate,
                "top3_answer_match_rate": round(raw["top3_answer_match_turns"] / count, 4) if count else 0.0,
                "question_type_accuracy": top1_rate,
            }
        return out

    qtype_metrics = _finalize_group(qtype_metrics_raw)
    task_metrics = _finalize_group(task_metrics_raw)

    full_rag_dataset = list(get_rag_eval_dataset(target_per_type=200))
    if selected_qtypes:
        allowed = set(selected_qtypes)
        full_rag_dataset = [
            row
            for row in full_rag_dataset
            if str(row.get("gold_question_type", "")).strip() in allowed
        ]
    full_rag_eval_total = len(full_rag_dataset)
    return {
        "total": total,
        "dataset_count": total,
        "dataset_requested_count": requested_count,
        "dataset_total_available": full_rag_eval_total,
        "dataset_selected_question_types": selected_qtypes or ["multiple_choice", "binary", "reasoning_reading"],
        "elapsed_ms": elapsed_ms,
        "metrics": {
            "retrieval_hit_rate": round(hit_turns / total, 4) if total else 0.0,
            "policy_answerable_rate": round(answerable_turns / total, 4) if total else 0.0,
            "avg_max_score": round(score_sum / total, 4) if total else 0.0,
            "top1_answer_match_rate": round(top1_match_turns / total, 4) if total else 0.0,
            "top3_answer_match_rate": round(top3_match_turns / total, 4) if total else 0.0,
            "routing_skipped": 1.0,
        },
        "question_type_metrics": qtype_metrics,
        "task_metrics": task_metrics,
        "details": details,
        "routing": {
            "enabled": False,
            "mode": "task_direct_retrieval",
        },
    }


def make_handler(runtime: Runtime):
    class RequestHandler(BaseHTTPRequestHandler):
        server_version = "AgentSimpleHTTP/2.0"

        def _json_response(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _text_response(self, content: str, status: int = HTTPStatus.OK) -> None:
            body = content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self._text_response("Not Found", HTTPStatus.NOT_FOUND)
                return
            data = file_path.read_bytes()
            content_type, _ = mimetypes.guess_type(str(file_path))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", (content_type or "application/octet-stream") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                body_len = int(raw_len)
            except ValueError:
                body_len = 0
            raw = self.rfile.read(body_len) if body_len > 0 else b"{}"
            if not raw:
                return {}
            try:
                loaded = json.loads(raw.decode("utf-8"))
            except Exception:
                return {}
            return loaded if isinstance(loaded, dict) else {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path or "/")

            if path == "/health":
                self._json_response(
                    {
                        "status": "ok",
                        "app": runtime.settings.app_name,
                        "env": runtime.settings.app_env,
                        "model_path": str(runtime.settings.model_path),
                        "boot_id": SERVER_BOOT_ID,
                        "boot_time_ms": SERVER_BOOT_TS_MS,
                    }
                )
                return

            if path == "/":
                self._serve_file(runtime.static_dir / "index.html")
                return
            if path == "/eval":
                self._serve_file(runtime.static_dir / "eval.html")
                return
            if path == "/data":
                self._serve_file(runtime.static_dir / "data.html")
                return
            if path == "/data/view":
                self._json_response(_get_data_view_payload(runtime))
                return

            eval_job_match = EVAL_JOB_ROUTE_PATTERN.match(path)
            if eval_job_match:
                job_id = eval_job_match.group(1)
                job = _get_eval_job(job_id)
                if job is None:
                    self._json_response({"error": f"unknown eval job: {job_id}"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._json_response(job)
                return

            if path.startswith("/static/"):
                rel = path.removeprefix("/static/").strip()
                target = (runtime.static_dir / rel).resolve()
                try:
                    target.relative_to(runtime.static_dir.resolve())
                except ValueError:
                    self._text_response("Forbidden", HTTPStatus.FORBIDDEN)
                    return
                self._serve_file(target)
                return

            history_match = HISTORY_ROUTE_PATTERN.match(path)
            if history_match:
                sid = history_match.group(1)
                rows = [row.model_dump(mode="json") for row in runtime.context_store.get_session_turns(sid)]
                self._json_response({"session_id": sid, "count": len(rows), "records": rows})
                return

            self._text_response("Not Found", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path or "/")
            payload = self._read_json()

            cancel_match = EVAL_JOB_CANCEL_ROUTE_PATTERN.match(path)
            if cancel_match:
                job_id = cancel_match.group(1)
                cancelled = _cancel_eval_job(job_id)
                if cancelled is None:
                    self._json_response({"error": f"unknown eval job: {job_id}"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._json_response(cancelled)
                return

            if path == "/session/new":
                sid = str(payload.get("session_id", "") or "").strip() or f"session-{uuid.uuid4().hex[:12]}"
                self._json_response({"session_id": sid, "created_at": int(time.time() * 1000)})
                return

            reset_match = RESET_ROUTE_PATTERN.match(path)
            if reset_match:
                sid = reset_match.group(1)
                deleted = runtime.context_store.clean_session(session_id=sid)
                self._json_response({"session_id": sid, "deleted_records": deleted})
                return

            if path == "/chat/turn":
                status, body = _chat_turn(runtime, payload)
                self._json_response(body, status=status)
                return

            if path == "/evaluate/route/start":
                try:
                    self._json_response(_start_eval_job(runtime, "route", payload))
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/evaluate/rag/start":
                try:
                    self._json_response(_start_eval_job(runtime, "rag", payload))
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/evaluate/route":
                try:
                    self._json_response(_evaluate_route(runtime, payload))
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/evaluate/rag":
                try:
                    self._json_response(_evaluate_rag(runtime, payload))
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._json_response({"error": f"Unsupported endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

    return RequestHandler


def _normalize_path_text(value: str) -> str:
    return str(value or "").replace("\\", "/").lower()


def _cleanup_previous_simple_server_processes() -> None:
    """Terminate stale simple_server processes from the same project before boot."""
    if psutil is None:
        print("[startup] psutil not available, skip stale-process cleanup.")
        return

    current_pid = os.getpid()
    project_root = PROJECT_ROOT.resolve()
    current_script = Path(__file__).resolve()
    current_script_norm = _normalize_path_text(str(current_script))

    victims: list[Any] = []
    for proc in psutil.process_iter(attrs=["pid", "cmdline", "cwd", "name"], ad_value=None):
        info = proc.info or {}
        pid = int(info.get("pid") or 0)
        if pid <= 0 or pid == current_pid:
            continue

        cmdline = info.get("cmdline") or []
        cmd_norm = _normalize_path_text(" ".join(str(part) for part in cmdline))
        if "simple_server.py" not in cmd_norm and "app.simple_server" not in cmd_norm:
            continue

        has_absolute_script = current_script_norm in cmd_norm
        has_relative_script = "app/simple_server.py" in cmd_norm
        has_module_script = "app.simple_server" in cmd_norm

        same_project_cwd = False
        cwd_raw = info.get("cwd")
        if cwd_raw:
            try:
                same_project_cwd = Path(cwd_raw).resolve() == project_root
            except Exception:
                same_project_cwd = False

        if not (has_absolute_script or (has_relative_script and same_project_cwd) or (has_module_script and same_project_cwd)):
            continue
        victims.append(proc)

    # Port-based fallback: if port 8000 is still occupied by a Python process from this project,
    # terminate it so the new boot can proceed with a clean runtime state.
    try:
        for conn in psutil.net_connections(kind="inet"):
            laddr = conn.laddr
            pid = int(conn.pid or 0)
            if not laddr or pid <= 0 or pid == current_pid:
                continue
            if int(getattr(laddr, "port", 0) or 0) != 8000:
                continue
            try:
                proc = psutil.Process(pid)
                info = proc.as_dict(attrs=["pid", "cmdline", "cwd", "name"])
            except Exception:
                continue
            cmd_norm = _normalize_path_text(" ".join(str(part) for part in (info.get("cmdline") or [])))
            name_norm = _normalize_path_text(str(info.get("name") or ""))
            if "python" not in name_norm and "python" not in cmd_norm:
                continue
            same_project_cwd = False
            cwd_raw = info.get("cwd")
            if cwd_raw:
                try:
                    same_project_cwd = Path(cwd_raw).resolve() == project_root
                except Exception:
                    same_project_cwd = False
            if not same_project_cwd:
                continue
            if proc not in victims:
                victims.append(proc)
    except Exception:
        pass

    if not victims:
        return

    print(f"[startup] found {len(victims)} stale simple_server process(es), terminating...")
    for proc in victims:
        try:
            proc.terminate()
        except Exception:
            continue

    _gone, alive = psutil.wait_procs(victims, timeout=3.0)
    if alive:
        for proc in alive:
            try:
                proc.kill()
            except Exception:
                continue
        _gone2, alive2 = psutil.wait_procs(alive, timeout=2.0)
    else:
        alive2 = []

    killed = len(victims) - len(alive2)
    print(f"[startup] cleanup finished, terminated {killed}/{len(victims)} process(es).")


def main() -> None:
    _cleanup_previous_simple_server_processes()
    host = "0.0.0.0"
    port = 8000
    server = ThreadingHTTPServer((host, port), make_handler(RUNTIME))
    print(f"Simple server running on http://127.0.0.1:{port}/ (Press CTRL+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
