from __future__ import annotations

from typing import Any

from src.eval.infra_assessment import summarize_infra_assessment


EVAL_TYPE_LABELS = {
    "route": "路由评估",
    "rag": "RAG评估",
    "full": "全链路评估",
    "infra": "基础设施评估",
}

STATUS_TEXT = {
    "pass": "通过",
    "warn": "告警",
    "fail": "失败",
    "unknown": "未知",
}


def _pct_text(value: float) -> str:
    return f"{max(0.0, float(value or 0.0)) * 100.0:.1f}%"


def _status_text(status: str) -> str:
    return STATUS_TEXT.get(str(status or "").strip().lower(), "未知")


def summarize_route_assessment(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics", {}) if isinstance(result.get("metrics"), dict) else {}
    qtype_acc = float(metrics.get("question_type_accuracy", 0.0) or 0.0)
    intent_acc = float(metrics.get("intent_accuracy", 0.0) or 0.0)
    joint_acc = float(metrics.get("joint_accuracy", 0.0) or 0.0)

    if joint_acc >= 0.95 and intent_acc >= 0.95:
        status = "pass"
    elif joint_acc >= 0.85 and intent_acc >= 0.85:
        status = "warn"
    else:
        status = "fail"

    section = {
        "key": "route",
        "label": "路由评估",
        "status": status,
        "status_text": _status_text(status),
        "highlights": [
            f"题型准确率 {_pct_text(qtype_acc)}",
            f"意图准确率 {_pct_text(intent_acc)}",
            f"联合准确率 {_pct_text(joint_acc)}",
        ],
    }
    return {
        "overall_status": status,
        "overall_status_text": _status_text(status),
        "overall_highlights": list(section["highlights"]),
        "sections": [section],
    }


def summarize_rag_assessment(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics", {}) if isinstance(result.get("metrics"), dict) else {}
    hit_rate = float(metrics.get("retrieval_hit_rate", 0.0) or 0.0)
    answerable_rate = float(metrics.get("policy_answerable_rate", 0.0) or 0.0)
    top1 = float(metrics.get("top1_answer_match_rate", 0.0) or 0.0)
    top3 = float(metrics.get("top3_answer_match_rate", 0.0) or 0.0)
    retrieval_avg_ms = float(metrics.get("retrieval_avg_ms", 0.0) or 0.0)
    retrieval_p95_ms = float(metrics.get("retrieval_p95_ms", 0.0) or 0.0)

    if hit_rate >= 0.95 and top1 >= 0.75:
        status = "pass"
    elif hit_rate >= 0.85 and top1 >= 0.55:
        status = "warn"
    else:
        status = "fail"

    section = {
        "key": "rag",
        "label": "RAG评估",
        "status": status,
        "status_text": _status_text(status),
        "highlights": [
            f"检索命中率 {_pct_text(hit_rate)}",
            f"可回答率 {_pct_text(answerable_rate)}",
            f"Top1 答案匹配率 {_pct_text(top1)}",
            f"Top3 答案匹配率 {_pct_text(top3)}",
            f"平均检索耗时 {retrieval_avg_ms:.1f}ms",
            f"P95 检索耗时 {retrieval_p95_ms:.1f}ms",
        ],
    }
    return {
        "overall_status": status,
        "overall_status_text": _status_text(status),
        "overall_highlights": list(section["highlights"]),
        "sections": [section],
    }


def summarize_full_assessment(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics", {}) if isinstance(result.get("metrics"), dict) else {}
    route_acc = float(metrics.get("route_intent_accuracy", 0.0) or 0.0)
    pipeline_acc = float(metrics.get("pipeline_accuracy", 0.0) or 0.0)
    hit_rate = float(metrics.get("rag_hit_rate", 0.0) or 0.0)
    final_success = float(metrics.get("final_success_rate", 0.0) or 0.0)

    if final_success >= 0.9 and pipeline_acc >= 0.9:
        status = "pass"
    elif final_success >= 0.75 and pipeline_acc >= 0.75:
        status = "warn"
    else:
        status = "fail"

    section = {
        "key": "full",
        "label": "全链路评估",
        "status": status,
        "status_text": _status_text(status),
        "highlights": [
            f"路由意图准确率 {_pct_text(route_acc)}",
            f"流程准确率 {_pct_text(pipeline_acc)}",
            f"检索命中率 {_pct_text(hit_rate)}",
            f"最终成功率 {_pct_text(final_success)}",
        ],
    }
    return {
        "overall_status": status,
        "overall_status_text": _status_text(status),
        "overall_highlights": list(section["highlights"]),
        "sections": [section],
    }


def build_eval_summary(eval_type: str, result: dict[str, Any]) -> dict[str, Any]:
    safe_result = result if isinstance(result, dict) else {}
    existing = safe_result.get("summary", {})
    if isinstance(existing, dict) and existing:
        return existing

    normalized = str(eval_type or "").strip().lower()
    if normalized == "route":
        return summarize_route_assessment(safe_result)
    if normalized == "rag":
        return summarize_rag_assessment(safe_result)
    if normalized == "full":
        return summarize_full_assessment(safe_result)
    if normalized == "infra":
        return summarize_infra_assessment(safe_result)
    return {
        "overall_status": "unknown",
        "overall_status_text": _status_text("unknown"),
        "overall_highlights": [f"评估类型 {EVAL_TYPE_LABELS.get(normalized, normalized or '未知')}"],
        "sections": [],
    }
