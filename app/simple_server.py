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
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
except Exception:  # pragma: no cover - optional runtime dependency
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
    Counter = None
    Histogram = None
    generate_latest = None

try:
    import psutil
except Exception:  # pragma: no cover - optional runtime dependency
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_runtime_dirs, get_settings, setup_logging
from src.context import ContextStore
from src.eval.eval_summary import EVAL_TYPE_LABELS, build_eval_summary
from src.eval.infra_assessment import run_docker_assessment, run_e2e_assessment, run_k8s_assessment
from src.eval.infra_assessment import summarize_infra_assessment
from src.eval.latest_eval_store import build_latest_eval_payload, load_latest_eval, save_latest_eval
from src.eval.web_eval_data import (
    FULL_CHAIN_EVAL_DATASET,
    PROMPT_EXAMPLES,
    QUESTION_TYPE_SAMPLE_BANK,
    ROUTE_EVAL_DATASET,
    get_rag_eval_dataset,
    get_question_type_samples,
)
from src.graph import GraphNodes, GraphRunner
from src.retrieval.chroma_connection import normalize_chroma_mode
from src.retrieval.retriever import Retriever
from src.routing import RouteDecisionEngine
from src.schemas import ContextTurnRecord, RouteRequest

HISTORY_ROUTE_PATTERN = re.compile(r"^/session/([^/]+)/history$")
RESET_ROUTE_PATTERN = re.compile(r"^/session/([^/]+)/reset$")
EVAL_JOB_ROUTE_PATTERN = re.compile(r"^/evaluate/job/([^/]+)$")
EVAL_JOB_CANCEL_ROUTE_PATTERN = re.compile(r"^/evaluate/job/([^/]+)/cancel$")
EVAL_JOB_CANCELLED_ERROR = "eval job cancelled by user"
METRICS_ROUTE_NORMALIZERS = (
    (HISTORY_ROUTE_PATTERN, "/session/{session_id}/history"),
    (RESET_ROUTE_PATTERN, "/session/{session_id}/reset"),
    (EVAL_JOB_ROUTE_PATTERN, "/evaluate/job/{job_id}"),
    (EVAL_JOB_CANCEL_ROUTE_PATTERN, "/evaluate/job/{job_id}/cancel"),
)
DATA_VIEW_SAMPLES_LOCK = threading.Lock()
DATA_VIEW_SAMPLES_CACHE: dict[str, Any] | None = None
DATA_VIEW_SAMPLES_CACHE_VERSION = 2

if Counter is not None and Histogram is not None:
    HTTP_REQUESTS_TOTAL = Counter(
        "rag_http_requests_total",
        "Total HTTP requests by method/path/status.",
        labelnames=("method", "path", "status"),
    )
    CHAT_TURNS_TOTAL = Counter(
        "rag_chat_turn_total",
        "Total chat turns.",
        labelnames=("status", "intent", "pipeline"),
    )
    CHAT_TURN_LATENCY_MS = Histogram(
        "rag_chat_turn_latency_ms",
        "Chat turn latency in milliseconds.",
        buckets=(25, 50, 100, 200, 400, 800, 1200, 2000, 5000, 10000, 30000),
    )
else:
    HTTP_REQUESTS_TOTAL = None
    CHAT_TURNS_TOTAL = None
    CHAT_TURN_LATENCY_MS = None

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
    "yes_no": "\u662f\u5426\u9898",
    "true_false": "\u5224\u65ad\u9898",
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
    reset_context_on_boot = str(os.environ.get("RESET_CONTEXT_ON_BOOT", "") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if reset_context_on_boot:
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
LATEST_EVAL_LOCK = threading.Lock()
LATEST_EVAL_FILENAME = "latest_eval_result.json"
LATEST_EVAL_TYPES = ("route", "rag", "full", "infra")
HOST_LATEST_INFRA_FILENAMES = ("latest_eval_result_infra_host.json", "infra_eval_manual_latest.json")

TEXT_MODEL_RECOMMENDATIONS = [
    {
        "model": "qwen-long",
        "label": "qwen-long",
        "recommended": True,
        "category": "默认推荐",
        "scenario": "适合当前路由判断、题型判断和较长上下文的纯文本任务",
        "availability_note": "2026-03-30 本地 API 实测可用",
    },
    {
        "model": "qwen-turbo",
        "label": "qwen-turbo",
        "recommended": False,
        "category": "速度优先备选",
        "scenario": "适合当前路由、重写、RAG 问答的纯文本对话任务",
        "availability_note": "2026-03-30 本地 API 实测可用",
    },
    {
        "model": "qwen-plus-2025-07-28",
        "label": "qwen-plus-2025-07-28",
        "recommended": False,
        "category": "当前不推荐",
        "scenario": "当前账号在 free tier only 模式下已返回额度耗尽",
        "availability_note": "2026-03-30 本地 API 实测 403：AllocationQuota.FreeTierOnly",
    },
    {
        "model": "qwen3.5-flash-2026-02-23",
        "label": "qwen3.5-flash-2026-02-23",
        "recommended": False,
        "category": "当前不推荐",
        "scenario": "当前账号在 free tier only 模式下已返回额度耗尽",
        "availability_note": "2026-03-30 本地 API 实测 403：AllocationQuota.FreeTierOnly",
    },
]


def _normalize_metrics_path(path: str) -> str:
    if not path:
        return "/"
    for pattern, normalized in METRICS_ROUTE_NORMALIZERS:
        if pattern.match(path):
            return normalized
    return path


def _record_http_request_metric(runtime: Runtime, method: str, path: str, status: int) -> None:
    if not bool(getattr(runtime.settings, "metrics_enabled", True)):
        return
    if HTTP_REQUESTS_TOTAL is None:
        return
    HTTP_REQUESTS_TOTAL.labels(method=method, path=_normalize_metrics_path(path), status=str(int(status))).inc()


def _record_chat_turn_metric(
    runtime: Runtime,
    *,
    status: int,
    intent: str,
    pipeline: str,
    latency_ms: float,
) -> None:
    if not bool(getattr(runtime.settings, "metrics_enabled", True)):
        return
    if CHAT_TURNS_TOTAL is not None:
        CHAT_TURNS_TOTAL.labels(status=str(int(status)), intent=intent or "unknown", pipeline=pipeline or "FALLBACK").inc()
    if CHAT_TURN_LATENCY_MS is not None:
        CHAT_TURN_LATENCY_MS.observe(max(0.0, float(latency_ms)))


def _check_chroma_backend(runtime: Runtime) -> tuple[bool, str]:
    mode = normalize_chroma_mode(getattr(runtime.settings, "chroma_client_mode", "local"))
    if mode == "http":
        try:
            client = runtime.context_store.client
            return bool(client.backend_ready()), "http"
        except Exception:
            return False, "http"
    chroma_dir = runtime.settings.chroma_persist_dir
    ok = chroma_dir.exists() and chroma_dir.is_dir() and os.access(chroma_dir, os.R_OK | os.W_OK)
    return bool(ok), "local"


def _build_health_payload(runtime: Runtime) -> tuple[dict[str, Any], bool]:
    model_path = runtime.settings.model_path
    log_dir = runtime.settings.log_dir
    inference_mode = str(getattr(runtime.settings, "model_inference_mode", "auto") or "auto").strip().lower()
    api_key = str(getattr(runtime.settings, "model_api_key", "") or "").strip()
    chroma_ready, chroma_mode = _check_chroma_backend(runtime)

    checks: dict[str, bool] = {
        "runtime_initialized": runtime.graph_runner is not None and runtime.retriever is not None,
        "model_path_exists": model_path.exists(),
        "chroma_backend_ready": chroma_ready,
        "chroma_dir_ready": chroma_ready,
        "log_dir_ready": log_dir.exists() and log_dir.is_dir() and os.access(log_dir, os.R_OK | os.W_OK),
        "api_key_configured": bool(api_key),
    }
    ready_checks = {
        "runtime_initialized": checks["runtime_initialized"],
        "chroma_backend_ready": checks["chroma_backend_ready"],
        "log_dir_ready": checks["log_dir_ready"],
    }
    # Current inference client is API-based; model path is informational and should not block readiness.
    if inference_mode != "stub":
        ready_checks["api_key_configured"] = checks["api_key_configured"]
    ready = all(ready_checks.values())
    payload: dict[str, Any] = {
        "status": "ok" if ready else "degraded",
        "ready": ready,
        "app": runtime.settings.app_name,
        "env": runtime.settings.app_env,
        "inference_mode": inference_mode,
        "chroma_mode": chroma_mode,
        "model_path": str(model_path),
        "chroma_persist_dir": str(runtime.settings.chroma_persist_dir),
        "boot_id": SERVER_BOOT_ID,
        "boot_time_ms": SERVER_BOOT_TS_MS,
        "checks": checks,
        "ready_checks": ready_checks,
        "current_model": str(getattr(runtime.settings, "model_api_name", "") or "").strip(),
        "recommended_text_models": TEXT_MODEL_RECOMMENDATIONS,
    }
    return payload, ready


def _pure_retrieval_elapsed_ms(retrieval: dict[str, Any]) -> float | None:
    if not isinstance(retrieval, dict):
        return None
    direct = retrieval.get("retrieval_elapsed_ms")
    if isinstance(direct, (int, float)):
        return round(float(direct), 3)
    profile = retrieval.get("retrieval_profile", {})
    if isinstance(profile, dict):
        vector_ms = profile.get("vector_query_elapsed_ms")
        if isinstance(vector_ms, (int, float)):
            return round(float(vector_ms), 3)
    elapsed_ms = retrieval.get("elapsed_ms")
    if isinstance(elapsed_ms, (int, float)):
        return round(float(elapsed_ms), 3)
    return None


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
        elif eval_type == "full":
            result = _evaluate_full(runtime, payload, progress_cb=progress_cb)
        elif eval_type == "infra":
            result = _evaluate_infra(runtime, payload, progress_cb=progress_cb)
        else:
            raise ValueError(f"unsupported eval type: {eval_type}")
        if _is_eval_job_cancel_requested(job_id):
            _cancel_eval_job(job_id)
            _persist_latest_eval(
                runtime,
                eval_type=eval_type,
                job_id=job_id,
                status="cancelled",
                error=EVAL_JOB_CANCELLED_ERROR,
            )
            return
        _complete_eval_job(job_id, result)
        _persist_latest_eval(
            runtime,
            eval_type=eval_type,
            job_id=job_id,
            status="completed",
            result=result,
        )
    except Exception as exc:  # noqa: BLE001
        if str(exc) == EVAL_JOB_CANCELLED_ERROR:
            _cancel_eval_job(job_id)
            _persist_latest_eval(
                runtime,
                eval_type=eval_type,
                job_id=job_id,
                status="cancelled",
                error=EVAL_JOB_CANCELLED_ERROR,
            )
            return
        _fail_eval_job(job_id, str(exc))
        _persist_latest_eval(
            runtime,
            eval_type=eval_type,
            job_id=job_id,
            status="failed",
            error=str(exc),
        )


def _start_eval_job(runtime: Runtime, eval_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    if eval_type == "route":
        total = len(ROUTE_EVAL_DATASET)
    elif eval_type == "rag":
        dataset, _, _ = _select_rag_eval_dataset(payload)
        total = len(dataset)
    elif eval_type == "full":
        total = len(FULL_CHAIN_EVAL_DATASET)
    elif eval_type == "infra":
        total = 3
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


def _latest_eval_file(runtime: Runtime, eval_type: str | None = None) -> Path:
    if eval_type:
        return runtime.settings.log_dir / f"latest_eval_result_{str(eval_type).strip().lower()}.json"
    return runtime.settings.log_dir / LATEST_EVAL_FILENAME


def _is_infra_context_unavailable(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    result = payload.get("result", payload)
    if not isinstance(result, dict):
        return False
    docker = result.get("docker", {}) if isinstance(result.get("docker"), dict) else {}
    k8s = result.get("k8s", {}) if isinstance(result.get("k8s"), dict) else {}
    docker_reason = str(docker.get("reason", "") or "").strip().lower()
    k8s_live = k8s.get("live", {}) if isinstance(k8s.get("live"), dict) else {}
    k8s_reason = str(k8s_live.get("reason", "") or "").strip().lower()
    docker_unavailable = docker_reason == "docker_unavailable_or_daemon_unreachable"
    kubectl_unavailable = k8s_reason == "kubectl_unavailable"
    return docker_unavailable or kubectl_unavailable


def _load_host_latest_infra_eval(runtime: Runtime) -> dict[str, Any] | None:
    for filename in HOST_LATEST_INFRA_FILENAMES:
        path = runtime.settings.log_dir / filename
        payload = load_latest_eval(path)
        if payload is None:
            continue
        if "saved_at_ms" in payload and "eval_type" in payload and "status" in payload:
            return payload
        if "metrics" not in payload:
            continue
        wrapped_result = dict(payload)
        wrapped_result["summary"] = summarize_infra_assessment(wrapped_result)
        wrapped = build_latest_eval_payload(
            eval_type="infra",
            job_id=f"host-{path.stem}",
            status="completed",
            result=wrapped_result,
        )
        try:
            wrapped["saved_at_ms"] = int(path.stat().st_mtime * 1000)
        except Exception:
            pass
        wrapped["source"] = "host"
        return wrapped
    return None


def _load_latest_eval(runtime: Runtime, eval_type: str | None = None) -> dict[str, Any] | None:
    with LATEST_EVAL_LOCK:
        payload = load_latest_eval(_latest_eval_file(runtime, eval_type))
        if str(eval_type or "").strip().lower() != "infra":
            return payload
        host_payload = _load_host_latest_infra_eval(runtime)
        if host_payload is None:
            return payload
        if payload is None:
            return host_payload
        if _is_infra_context_unavailable(payload):
            return host_payload
        payload_saved_at = int(payload.get("saved_at_ms", 0) or 0) if isinstance(payload, dict) else 0
        host_saved_at = int(host_payload.get("saved_at_ms", 0) or 0)
        return host_payload if host_saved_at >= payload_saved_at else payload


def _load_latest_eval_by_type(runtime: Runtime) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for eval_type in LATEST_EVAL_TYPES:
        payload = _load_latest_eval(runtime, eval_type)
        if payload is None:
            out[eval_type] = {
                "exists": False,
                "eval_type": eval_type,
                "eval_type_label": EVAL_TYPE_LABELS.get(eval_type, eval_type),
            }
            continue
        row = {
            "exists": True,
            "eval_type": eval_type,
            "eval_type_label": EVAL_TYPE_LABELS.get(eval_type, eval_type),
        }
        row.update(payload)
        out[eval_type] = row
    return out


def _save_latest_eval(runtime: Runtime, payload: dict[str, Any], eval_type: str | None = None) -> None:
    with LATEST_EVAL_LOCK:
        save_latest_eval(_latest_eval_file(runtime, eval_type), payload)


def _persist_latest_eval(
    runtime: Runtime,
    *,
    eval_type: str,
    job_id: str,
    status: str,
    result: dict[str, Any] | None = None,
    error: str = "",
) -> None:
    safe_result = result if isinstance(result, dict) else None
    if safe_result is not None:
        safe_result["summary"] = build_eval_summary(eval_type, safe_result)
    payload = build_latest_eval_payload(
        eval_type=eval_type,
        job_id=job_id,
        status=status,
        result=safe_result,
        error=error,
    )
    try:
        _save_latest_eval(runtime, payload)
        _save_latest_eval(runtime, payload, eval_type=eval_type)
    except Exception:
        return


def _evaluate_infra(
    runtime: Runtime,
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    total_steps = 3
    if progress_cb is not None:
        progress_cb(0, total_steps, "")

    docker_skip_build = _parse_bool_flag(payload.get("docker_skip_build"), default=False)
    docker_skip_runtime = _parse_bool_flag(payload.get("docker_skip_runtime_probe"), default=False)
    docker_build_timeout = float(payload.get("docker_build_timeout_seconds") or 1200.0)
    docker_startup_timeout = float(payload.get("docker_startup_timeout_seconds") or 120.0)
    docker_chat_timeout = float(payload.get("docker_chat_timeout_seconds") or 30.0)
    docker_image_tag = (
        str(payload.get("docker_image_tag") or "science-qa-rag-platform:eval").strip()
        or "science-qa-rag-platform:eval"
    )

    docker_result = run_docker_assessment(
        project_root=PROJECT_ROOT,
        image_tag=docker_image_tag,
        skip_build=docker_skip_build,
        skip_runtime_probe=docker_skip_runtime,
        build_timeout_seconds=docker_build_timeout,
        startup_timeout_seconds=docker_startup_timeout,
        chat_timeout_seconds=docker_chat_timeout,
    )
    if progress_cb is not None:
        progress_cb(1, total_steps, "docker")

    k8s_namespace = str(payload.get("k8s_namespace") or "rag-qa").strip() or "rag-qa"
    k8s_timeout_seconds = float(payload.get("k8s_timeout_seconds") or 20.0)
    k8s_result = run_k8s_assessment(
        manifest_dir=PROJECT_ROOT / "k8s",
        namespace=k8s_namespace,
        timeout_seconds=k8s_timeout_seconds,
    )
    if progress_cb is not None:
        progress_cb(2, total_steps, "k8s")

    e2e_requests = int(payload.get("e2e_requests") or 30)
    e2e_concurrency = int(payload.get("e2e_concurrency") or 4)
    e2e_turn_timeout = max(8.0, float(payload.get("e2e_turn_timeout_seconds") or runtime.settings.model_api_timeout_seconds + 10.0))
    e2e_questions = [str(item.get("input", "")).strip() for item in ROUTE_EVAL_DATASET if isinstance(item, dict)]
    e2e_result = run_e2e_assessment(
        run_turn=lambda session_id, user_question: _run_with_timeout(
            lambda: runtime.graph_runner.run_turn(session_id=session_id, user_question=user_question),
            timeout_seconds=e2e_turn_timeout,
            timeout_message=f"e2e turn timeout after {e2e_turn_timeout:.1f}s",
        ),
        questions=e2e_questions,
        requests=e2e_requests,
        concurrency=e2e_concurrency,
        timeout_seconds=max(60.0, e2e_turn_timeout),
    )
    if progress_cb is not None:
        progress_cb(3, total_steps, "e2e")

    docker_ready = bool(docker_result.get("runtime", {}).get("ready", False))
    docker_health_ok = bool(docker_result.get("runtime", {}).get("health_reliable", False))
    docker_limited_ready = bool(docker_result.get("resource_probe", {}).get("ready", False))
    docker_image_size_mb = 0.0
    try:
        docker_image_size_mb = round(float(docker_result.get("image", {}).get("size_bytes", 0) or 0) / (1024.0 * 1024.0), 3)
    except Exception:
        docker_image_size_mb = 0.0
    k8s_static_pass_rate = float(k8s_result.get("static", {}).get("pass_rate", 0.0) or 0.0)
    k8s_live_ready_rate = float(k8s_result.get("live", {}).get("pods", {}).get("ready_rate", 0.0) or 0.0)
    e2e_summary = e2e_result.get("summary", {}) if isinstance(e2e_result.get("summary"), dict) else {}
    e2e_latency = e2e_summary.get("latency_ms", {}) if isinstance(e2e_summary.get("latency_ms"), dict) else {}

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    context_unavailable = bool(
        str(docker_result.get("reason", "") or "").strip().lower() == "docker_unavailable_or_daemon_unreachable"
        or str(k8s_result.get("live", {}).get("reason", "") or "").strip().lower() == "kubectl_unavailable"
    )
    result = {
        "total": total_steps,
        "dataset_count": total_steps,
        "elapsed_ms": elapsed_ms,
        "context_unavailable": context_unavailable,
        "metrics": {
            "docker_ready": 1.0 if docker_ready else 0.0,
            "docker_health_ok": 1.0 if docker_health_ok else 0.0,
            "docker_limited_ready": 1.0 if docker_limited_ready else 0.0,
            "docker_build_ms": float(docker_result.get("build", {}).get("elapsed_ms", 0.0) or 0.0),
            "docker_startup_ms": float(docker_result.get("runtime", {}).get("ready_elapsed_ms", 0.0) or 0.0),
            "docker_image_size_mb": docker_image_size_mb,
            "docker_limited_chat_latency_ms": float(docker_result.get("resource_probe", {}).get("smoke_chat_latency_ms", 0.0) or 0.0),
            "k8s_static_pass_rate": round(k8s_static_pass_rate, 4),
            "k8s_live_ready_rate": round(k8s_live_ready_rate, 4),
            "e2e_success_rate": float(e2e_summary.get("success_rate", 0.0) or 0.0),
            "e2e_qps": float(e2e_summary.get("achieved_qps", 0.0) or 0.0),
            "e2e_p95_ms": float(e2e_latency.get("p95", 0.0) or 0.0),
        },
        "docker": docker_result,
        "k8s": k8s_result,
        "e2e": e2e_result,
    }
    if context_unavailable:
        result["context_hint"] = "当前服务运行在容器内，容器内无法直接访问宿主机 Docker 或 Kubernetes；评估页会优先展示宿主机最近一次基础设施评估结果。"
    result["summary"] = summarize_infra_assessment(result)
    return result


def _parse_history_lines(history_lines: list[str]) -> list[dict[str, str]]:
    rounds: list[dict[str, str]] = []
    pending_user = ""
    pending_assistant = ""
    user_prefixes = ("用户:", "鐢ㄦ埛:")
    assistant_prefixes = ("助手:", "鍔╂墜:")
    for raw_line in history_lines:
        line = str(raw_line or "").strip()
        if not line:
            continue
        matched_user_prefix = next((prefix for prefix in user_prefixes if line.startswith(prefix)), "")
        if matched_user_prefix:
            if pending_user or pending_assistant:
                rounds.append(
                    {
                        "user_question": pending_user,
                        "system_response": pending_assistant,
                    }
                )
                pending_assistant = ""
            pending_user = line.removeprefix(matched_user_prefix).strip()
            continue
        matched_assistant_prefix = next((prefix for prefix in assistant_prefixes if line.startswith(prefix)), "")
        if matched_assistant_prefix:
            pending_assistant = line.removeprefix(matched_assistant_prefix).strip()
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


def _build_prompt_examples_from_samples(samples: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for qtype in ("multiple_choice", "binary", "reasoning_reading"):
        rows = samples.get(qtype, [])
        if not rows:
            continue
        row = rows[0]
        out.append(
            {
                "id": f"high_hit_{qtype}",
                "input": row.get("input", ""),
                "history": [],
                "gold_question_type": qtype,
                "gold_intent": "solve_question_rag",
                "expected_pipeline": "RAG_SOLVE",
                "need_rewrite": False,
                "note": "high_hit_verified_sample",
                "source_dataset": row.get("source_dataset", ""),
                "record_id": row.get("record_id", ""),
                "task": row.get("task", ""),
            }
        )
    return out


def _build_high_quality_question_type_samples(
    runtime: Runtime,
    *,
    limit_per_type: int = 5,
    candidate_per_type: int = 40,
) -> dict[str, list[dict[str, Any]]]:
    per_type = max(1, int(limit_per_type))
    candidate_size = max(per_type, int(candidate_per_type))
    dataset = get_rag_eval_dataset(target_per_type=candidate_size)
    grouped_candidates: dict[str, list[dict[str, Any]]] = {
        "multiple_choice": [],
        "binary": [],
        "reasoning_reading": [],
    }
    for row in dataset:
        qtype = str(row.get("gold_question_type", "")).strip()
        if qtype not in grouped_candidates:
            continue
        bucket = grouped_candidates[qtype]
        if len(bucket) < candidate_size:
            bucket.append(row)

    selected: dict[str, list[dict[str, Any]]] = {}
    for qtype, candidates in grouped_candidates.items():
        scored: list[tuple[tuple[int, int, int, float], dict[str, Any]]] = []
        for row in candidates:
            query_text = str(row.get("input", "") or "").strip()
            task_name = str(row.get("task", "") or "").strip()
            result = runtime.retriever.retrieve_with_policy(
                query=query_text,
                intent="solve_question_rag",
                need_type="need1",
                question_type=qtype,
                rewritten_question=query_text,
                context_data={},
                task=task_name,
                top_k=5,
                threshold=0.0,
            )
            hits = result.get("hits", []) if isinstance(result.get("hits"), list) else []
            top1_text = str(hits[0].get("text", "")) if hits else ""
            top3_text = "\n".join(str(hit.get("text", "")) for hit in hits[:3])
            answer_text = str(row.get("answer_text", "") or "")
            top1_match = _answer_match(answer_text, top1_text)
            top3_match = _answer_match(answer_text, top3_text)
            max_score = _max_score(result)
            sort_key = (1 if top1_match else 0, 1 if top3_match else 0, 1 if hits else 0, float(max_score))
            scored.append((sort_key, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        preferred = [row for key, row in scored if key[0] == 1 or key[1] == 1 or key[2] == 1]
        picked_rows = preferred[:per_type]
        if len(picked_rows) < per_type:
            fallback_rows = [row for _, row in scored if row not in picked_rows]
            picked_rows.extend(fallback_rows[: max(0, per_type - len(picked_rows))])
        selected[qtype] = picked_rows

    return selected


def _data_view_cache_file(runtime: Runtime) -> Path:
    return runtime.settings.log_dir / "data_view_samples_cache.json"


def _normalize_data_view_samples(raw: Any, *, limit_per_type: int = 5) -> dict[str, list[dict[str, Any]]]:
    expected = ("multiple_choice", "binary", "reasoning_reading")
    out: dict[str, list[dict[str, Any]]] = {}
    max_rows = max(1, int(limit_per_type))
    source = raw if isinstance(raw, dict) else {}
    for key in expected:
        rows = source.get(key, [])
        if not isinstance(rows, list):
            out[key] = []
            continue
        out[key] = [row for row in rows if isinstance(row, dict)][:max_rows]
    return out


def _get_fast_fallback_data_view_samples(limit_per_type: int = 5) -> dict[str, list[dict[str, Any]]]:
    limit = max(1, int(limit_per_type))
    bank = QUESTION_TYPE_SAMPLE_BANK
    out: dict[str, list[dict[str, Any]]] = {
        "multiple_choice": list(bank.get("multiple_choice", []))[:limit],
        "reasoning_reading": list(bank.get("reasoning_reading", []))[:limit],
    }
    yes_rows = list(bank.get("yes_no", []))
    tf_rows = list(bank.get("true_false", []))
    binary_rows: list[dict[str, Any]] = []
    for idx in range(max(len(yes_rows), len(tf_rows))):
        if idx < len(yes_rows):
            binary_rows.append(yes_rows[idx])
        if idx < len(tf_rows):
            binary_rows.append(tf_rows[idx])
    out["binary"] = binary_rows[:limit]
    return out


def _build_data_view_payload_from_samples(
    high_samples: dict[str, list[dict[str, Any]]],
    *,
    include_rag_stats: bool = False,
) -> dict[str, Any]:
    rag_eval_dataset: list[dict[str, Any]] = []
    rag_distribution: dict[str, int] = {}
    data_warning = ""
    if include_rag_stats:
        try:
            rag_eval_dataset = _run_with_timeout(
                lambda: get_rag_eval_dataset(target_per_type=200),
                timeout_seconds=2.0,
                timeout_message="rag_eval_dataset_timeout_after_2s",
            )
            for row in rag_eval_dataset:
                key = str(row.get("gold_question_type", "unknown"))
                rag_distribution[key] = rag_distribution.get(key, 0) + 1
        except Exception as exc:
            # When raw datasets are absent (e.g., container only mounts .chroma),
            # keep the page available with fallback samples instead of returning 502.
            data_warning = f"rag_eval_dataset_unavailable: {exc}"

    payload = {
        "question_type_samples": high_samples,
        "prompt_examples": _build_prompt_examples_from_samples(high_samples) or PROMPT_EXAMPLES,
        "route_eval_dataset": ROUTE_EVAL_DATASET,
        "route_eval_dataset_total": len(ROUTE_EVAL_DATASET),
        "rag_eval_dataset_total": len(rag_eval_dataset),
        "rag_eval_question_type_distribution": rag_distribution,
        "infra_eval_dataset_total": 3,
    }
    if data_warning:
        payload["warning"] = data_warning
    return payload


def _is_data_view_samples_valid(samples: dict[str, list[dict[str, Any]]]) -> bool:
    mc_rows = samples.get("multiple_choice", [])
    binary_rows = samples.get("binary", [])
    reasoning_rows = samples.get("reasoning_reading", [])
    if not (mc_rows and binary_rows and reasoning_rows):
        return False

    def _require_answer(row: dict[str, Any]) -> bool:
        answer = str(row.get("answer_text", "") or row.get("answer", "")).strip()
        return bool(answer)

    def _require_meta(row: dict[str, Any]) -> bool:
        required = ("task", "grade", "subject", "topic", "category")
        return all(bool(str(row.get(field, "")).strip()) for field in required)

    def _require_reasoning_context(row: dict[str, Any]) -> bool:
        return bool(str(row.get("context", "")).strip())

    if not all(_require_answer(row) and _require_meta(row) for row in mc_rows if isinstance(row, dict)):
        return False
    if not all(_require_answer(row) and _require_meta(row) for row in binary_rows if isinstance(row, dict)):
        return False
    if not all(_require_answer(row) and _require_reasoning_context(row) for row in reasoning_rows if isinstance(row, dict)):
        return False
    return True


def _load_data_view_samples_from_disk(runtime: Runtime) -> dict[str, list[dict[str, Any]]] | None:
    cache_file = _data_view_cache_file(runtime)
    if not cache_file.exists():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if int(payload.get("cache_version", 0) or 0) != DATA_VIEW_SAMPLES_CACHE_VERSION:
        return None
    normalized = _normalize_data_view_samples(payload.get("question_type_samples", {}), limit_per_type=5)
    if not any(normalized.values()):
        return None
    if not _is_data_view_samples_valid(normalized):
        return None
    return normalized


def _save_data_view_samples_to_disk(runtime: Runtime, high_samples: dict[str, list[dict[str, Any]]]) -> None:
    cache_file = _data_view_cache_file(runtime)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "saved_at_ms": int(time.time() * 1000),
        "cache_version": DATA_VIEW_SAMPLES_CACHE_VERSION,
        "question_type_samples": high_samples,
    }
    cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_data_view_payload(runtime: Runtime) -> dict[str, Any]:
    global DATA_VIEW_SAMPLES_CACHE

    with DATA_VIEW_SAMPLES_LOCK:
        cached = DATA_VIEW_SAMPLES_CACHE
    if cached is not None:
        return cached

    disk_samples = _load_data_view_samples_from_disk(runtime)
    if disk_samples is not None:
        payload = _build_data_view_payload_from_samples(disk_samples, include_rag_stats=False)
        payload["cache_source"] = "disk"
        with DATA_VIEW_SAMPLES_LOCK:
            DATA_VIEW_SAMPLES_CACHE = payload
        return payload

    try:
        fallback_raw = get_question_type_samples(limit_per_type=5)
    except Exception as exc:
        fallback_raw = _get_fast_fallback_data_view_samples(limit_per_type=5)
        fallback_warning = f"question_type_samples_fallback: {exc}"
    else:
        fallback_warning = ""
    fallback_samples = _normalize_data_view_samples(fallback_raw, limit_per_type=5)
    payload = _build_data_view_payload_from_samples(fallback_samples, include_rag_stats=False)
    payload["cache_source"] = "generated"
    if fallback_warning:
        payload["warning"] = fallback_warning
    try:
        _save_data_view_samples_to_disk(runtime, fallback_samples)
    except Exception:
        pass
    with DATA_VIEW_SAMPLES_LOCK:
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
    retrieval_elapsed_ms = _pure_retrieval_elapsed_ms(retrieval)

    flow = [
        f"1) \u9700\u6c42\u5224\u65ad\uff1a{INTENT_LABELS.get(intent, intent)}\uff08pipeline={_pipeline_from_intent(intent)}\uff09",
        f"2) \u9898\u578b\u5224\u65ad\uff1a{QUESTION_TYPE_LABELS.get(question_type, question_type)}",
        f"3) \u63d0\u95ee\u91cd\u5199\u540e\u63d0\u95ee\u4e3a\uff1a{rewritten or state.get('user_question', '')}",
        f"4) RAG\u68c0\u7d22\uff1a\u547d\u4e2d {len(hits)} \u6761\uff0c\u6700\u9ad8\u5206 {_max_score(retrieval)}",
        f"5) \u6a21\u578b\u63a8\u7406\uff1acode={inference.get('code', 'N/A')}\uff0cmessage={inference.get('message', '')}",
        (
            "6) \u8017\u65f6\uff1a"
            f"\u8def\u7531 {milestones.get('time_to_route_ms')} ms\uff0c"
            f"\u7eafRAG\u68c0\u7d22 {retrieval_elapsed_ms} ms\uff0c"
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
        _record_chat_turn_metric(
            runtime,
            status=int(HTTPStatus.BAD_REQUEST),
            intent="unknown",
            pipeline="FALLBACK",
            latency_ms=0.0,
        )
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
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        _record_chat_turn_metric(
            runtime,
            status=int(HTTPStatus.GATEWAY_TIMEOUT),
            intent="unknown",
            pipeline="FALLBACK",
            latency_ms=latency_ms,
        )
        return HTTPStatus.GATEWAY_TIMEOUT, {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        _record_chat_turn_metric(
            runtime,
            status=int(HTTPStatus.INTERNAL_SERVER_ERROR),
            intent="unknown",
            pipeline="FALLBACK",
            latency_ms=latency_ms,
        )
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
    _record_chat_turn_metric(
        runtime,
        status=int(HTTPStatus.OK),
        intent=intent,
        pipeline=pipeline,
        latency_ms=latency_ms,
    )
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
    result = {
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
    result["summary"] = build_eval_summary("route", result)
    return result


def _evaluate_rag(
    runtime: Runtime,
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    dataset, requested_count, selected_qtypes = _select_rag_eval_dataset(payload)

    details: list[dict[str, Any]] = []
    retrieval_elapsed_values_ms: list[float] = []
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

    def _quantile_ms(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(float(item) for item in values)
        idx = int(max(0.0, min(1.0, float(p))) * (len(ordered) - 1))
        return round(float(ordered[idx]), 3)

    for idx, item in enumerate(dataset, start=1):
        query_text = str(item.get("input", "") or "").strip()
        gold_qtype = str(item.get("gold_question_type", "unknown"))
        task_name = str(item.get("task", "") or "").strip()
        retrieval_timeout_seconds = max(8.0, float(runtime.settings.model_api_timeout_seconds))
        retrieval_started = time.perf_counter()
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
        retrieval_profile = retrieval.get("retrieval_profile", {}) if isinstance(retrieval.get("retrieval_profile"), dict) else {}
        retrieval_elapsed_ms = round(float(retrieval_profile.get("vector_query_elapsed_ms", 0.0) or 0.0), 3)
        if retrieval_elapsed_ms <= 0.0:
            retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000.0, 3)
        retrieval_elapsed_values_ms.append(retrieval_elapsed_ms)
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
                "retrieval_elapsed_ms": retrieval_elapsed_ms,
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
    result = {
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
            "retrieval_avg_ms": round(sum(retrieval_elapsed_values_ms) / total, 3) if total else 0.0,
            "retrieval_p95_ms": _quantile_ms(retrieval_elapsed_values_ms, 0.95),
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
    result["summary"] = build_eval_summary("rag", result)
    return result


def _evaluate_full(
    runtime: Runtime,
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    _ = payload
    dataset = FULL_CHAIN_EVAL_DATASET

    details: list[dict[str, Any]] = []
    route_ok = 0
    pipeline_ok = 0
    rag_ok = 0
    final_ok = 0
    started = time.perf_counter()
    total = len(dataset)
    if progress_cb is not None:
        progress_cb(0, total, "")

    for idx, item in enumerate(dataset, start=1):
        session_id = f"full-{uuid.uuid4().hex[:12]}"
        runtime.context_store.clean_session(session_id=session_id)
        _seed_history(runtime, session_id, item.get("history", []))

        row_started = time.perf_counter()
        try:
            turn_timeout_seconds = max(10.0, float(runtime.settings.model_api_timeout_seconds) + 10.0)
            state = _run_with_timeout(
                lambda: runtime.graph_runner.run_turn(session_id=session_id, user_question=item["input"]),
                timeout_seconds=turn_timeout_seconds,
                timeout_message=f"full-chain turn timeout after {turn_timeout_seconds:.1f}s",
            )
            error = ""
        except TimeoutError as exc:
            state = {}
            error = str(exc)
        except Exception as exc:  # noqa: BLE001
            state = {}
            error = str(exc)
        row_elapsed = round((time.perf_counter() - row_started) * 1000.0, 3)

        route = state.get("route", {}) if isinstance(state.get("route"), dict) else {}
        retrieval = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
        inference = state.get("inference", {}) if isinstance(state.get("inference"), dict) else {}
        intent = str(state.get("intent", route.get("intent", "unknown")))
        question_type = str(state.get("question_type", route.get("question_type", "unknown")))
        pipeline = _pipeline_from_intent(intent)
        route_match = intent == item.get("gold_intent")
        pipeline_match = pipeline == item.get("expected_pipeline")
        hits = retrieval.get("hits", []) if isinstance(retrieval.get("hits"), list) else []
        rag_match = len(hits) > 0
        final_match = bool(state.get("final_response", "")) and int(inference.get("code", 200) or 200) == 200

        if route_match:
            route_ok += 1
        if pipeline_match:
            pipeline_ok += 1
        if rag_match:
            rag_ok += 1
        if final_match:
            final_ok += 1

        details.append(
            {
                "id": item["id"],
                "input": item["input"],
                "gold_intent": item.get("gold_intent"),
                "pred_intent": intent,
                "gold_question_type": item.get("gold_question_type"),
                "pred_question_type": question_type,
                "expected_pipeline": item.get("expected_pipeline"),
                "pred_pipeline": pipeline,
                "route_match": route_match,
                "pipeline_match": pipeline_match,
                "rag_match": rag_match,
                "final_match": final_match,
                "hits_count": len(hits),
                "max_score": _max_score(retrieval),
                "status": state.get("status", "failed"),
                "trace": state.get("trace", []),
                "elapsed_ms": row_elapsed,
                "error": error,
            }
        )
        if progress_cb is not None:
            progress_cb(idx, total, str(item.get("id", "")))

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    result = {
        "total": total,
        "dataset_count": total,
        "elapsed_ms": elapsed_ms,
        "metrics": {
            "route_intent_accuracy": round(route_ok / total, 4) if total else 0.0,
            "pipeline_accuracy": round(pipeline_ok / total, 4) if total else 0.0,
            "rag_hit_rate": round(rag_ok / total, 4) if total else 0.0,
            "final_success_rate": round(final_ok / total, 4) if total else 0.0,
        },
        "details": details,
    }
    result["summary"] = build_eval_summary("full", result)
    return result


def make_handler(runtime: Runtime):
    class RequestHandler(BaseHTTPRequestHandler):
        server_version = "AgentSimpleHTTP/2.0"
        _metrics_path_label = "/"

        def _mark_response(self, status: int) -> None:
            _record_http_request_metric(
                runtime,
                method=str(getattr(self, "command", "") or "GET"),
                path=str(getattr(self, "_metrics_path_label", "/") or "/"),
                status=int(status),
            )

        def _json_response(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self._mark_response(status)

        def _text_response(self, content: str, status: int = HTTPStatus.OK) -> None:
            body = content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self._mark_response(status)

        def _metrics_response(self) -> None:
            if not bool(getattr(runtime.settings, "metrics_enabled", True)):
                self._text_response("metrics disabled", HTTPStatus.NOT_FOUND)
                return
            if generate_latest is None:
                self._text_response("prometheus_client is not installed", HTTPStatus.SERVICE_UNAVAILABLE)
                return
            body = generate_latest()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self._mark_response(HTTPStatus.OK)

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
            self._mark_response(HTTPStatus.OK)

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
            self._metrics_path_label = path

            if path == "/health":
                payload, _ = _build_health_payload(runtime)
                payload["status"] = "ok"
                self._json_response(payload, status=HTTPStatus.OK)
                return

            if path == "/ready":
                payload, ready = _build_health_payload(runtime)
                self._json_response(payload, status=HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE)
                return

            if path == "/live":
                self._json_response({"status": "ok", "boot_id": SERVER_BOOT_ID, "boot_time_ms": SERVER_BOOT_TS_MS})
                return

            if path == str(getattr(runtime.settings, "metrics_path", "/metrics") or "/metrics"):
                self._metrics_response()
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

            if path == "/evaluate/latest":
                latest_eval = _load_latest_eval(runtime)
                if latest_eval is None:
                    self._json_response({"exists": False})
                    return
                payload = {"exists": True}
                payload.update(latest_eval)
                self._json_response(payload)
                return

            if path == "/evaluate/latest/by-type":
                self._json_response(_load_latest_eval_by_type(runtime))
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
            self._metrics_path_label = path
            payload = self._read_json()

            cancel_match = EVAL_JOB_CANCEL_ROUTE_PATTERN.match(path)
            if cancel_match:
                job_id = cancel_match.group(1)
                cancelled = _cancel_eval_job(job_id)
                if cancelled is None:
                    self._json_response({"error": f"unknown eval job: {job_id}"}, status=HTTPStatus.NOT_FOUND)
                    return
                _persist_latest_eval(
                    runtime,
                    eval_type=str(cancelled.get("eval_type", "")),
                    job_id=str(cancelled.get("job_id", "")),
                    status=str(cancelled.get("status", "cancelled") or "cancelled"),
                    error=str(cancelled.get("error", EVAL_JOB_CANCELLED_ERROR)),
                )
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

            if path == "/evaluate/full/start":
                try:
                    self._json_response(_start_eval_job(runtime, "full", payload))
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/evaluate/infra/start":
                try:
                    self._json_response(_start_eval_job(runtime, "infra", payload))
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

            if path == "/evaluate/full":
                try:
                    self._json_response(_evaluate_full(runtime, payload))
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/evaluate/infra":
                try:
                    result = _evaluate_infra(runtime, payload)
                except ValueError as exc:
                    self._json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                _persist_latest_eval(
                    runtime,
                    eval_type="infra",
                    job_id=f"sync-{uuid.uuid4().hex[:12]}",
                    status="completed",
                    result=result,
                )
                self._json_response(result)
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
    enable_startup_process_cleanup = str(os.environ.get("ENABLE_STARTUP_PROCESS_CLEANUP", "") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if enable_startup_process_cleanup:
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
