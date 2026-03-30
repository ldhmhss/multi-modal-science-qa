from __future__ import annotations

import time
import uuid
import re
from typing import Any

from src.agent_fallback import STANDARD_REJECT_TEXT
from src.config import get_settings
from src.context import ContextStore
from src.graph.state import GraphState
from src.inference import build_prompt
from src.mcp_tools import (
    AgentFallbackService,
    ModelInferenceService,
    mcp_agent_fallback,
)
from src.retrieval.retriever import Retriever
from src.retrieval.metadata_filter import build_metadata_filter
from src.rewrite.normalizer import rewrite_question
from src.routing import RouteDecisionEngine
from src.schemas import ContextTurnRecord, ModelInferenceRequest, RouteRequest


def _append_trace(state: GraphState, node_name: str) -> list[str]:
    existing = state.get("trace")
    trace = list(existing) if isinstance(existing, list) else []
    trace.append(node_name)
    return trace


def _history_context_payload(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history:
        return {}
    last = history[-1]
    payload: dict[str, Any] = {}
    for key in ("grade", "subject", "topic", "category", "skill"):
        value = last.get("metadata", {}).get(key) or last.get(key, "")
        if isinstance(value, str) and value.strip():
            payload[key] = value.strip()
    return payload


def _ensure_timing(state: GraphState, *, turn_started_at: float | None = None) -> dict[str, Any]:
    existing = state.get("timing")
    timing = dict(existing) if isinstance(existing, dict) else {}

    node_elapsed = timing.get("node_elapsed_ms")
    milestones = timing.get("milestones_ms")
    timing["node_elapsed_ms"] = dict(node_elapsed) if isinstance(node_elapsed, dict) else {}
    timing["milestones_ms"] = dict(milestones) if isinstance(milestones, dict) else {}

    if turn_started_at is not None:
        timing["turn_start_perf_counter"] = float(turn_started_at)
    elif not isinstance(timing.get("turn_start_perf_counter"), (int, float)):
        timing["turn_start_perf_counter"] = time.perf_counter()
    return timing


def _elapsed_from_turn_start_ms(timing: dict[str, Any]) -> float:
    turn_start = timing.get("turn_start_perf_counter")
    if not isinstance(turn_start, (int, float)):
        return 0.0
    return round((time.perf_counter() - float(turn_start)) * 1000.0, 3)


def _record_node_timing(
    state: GraphState,
    *,
    node_name: str,
    node_started: float,
    milestone_key: str | None = None,
) -> dict[str, Any]:
    timing = _ensure_timing(state)
    node_elapsed = round((time.perf_counter() - node_started) * 1000.0, 3)
    node_elapsed_map = timing.get("node_elapsed_ms", {})
    if isinstance(node_elapsed_map, dict):
        node_elapsed_map[node_name] = node_elapsed
        timing["node_elapsed_ms"] = node_elapsed_map
    if milestone_key:
        milestones = timing.get("milestones_ms", {})
        if isinstance(milestones, dict):
            milestones[milestone_key] = _elapsed_from_turn_start_ms(timing)
            timing["milestones_ms"] = milestones
    return timing


def _mark_milestone_now(timing: dict[str, Any], milestone_key: str) -> dict[str, Any]:
    milestones = timing.get("milestones_ms", {})
    if not isinstance(milestones, dict):
        milestones = {}
    milestones[milestone_key] = _elapsed_from_turn_start_ms(timing)
    timing["milestones_ms"] = milestones
    return timing


def _candidate_question_only(raw: str) -> str:
    text = str(raw or "").replace("\r\n", "\n").strip()
    if not text:
        return ""

    # Prefer explicit "Question:" / "题目:" field.
    patterns = [
        r"(?is)\bquestion\s*:\s*(.+?)(?:\n|$|\bchoices?\b\s*:|\banswerindex\b\s*:|\banswer\b\s*:|\bhint\b\s*:|\blecture\b\s*:|\bsolution\b\s*:)",
        r"(?is)题目\s*[:：]\s*(.+?)(?:\n|$|选项\s*[:：]|答案\s*[:：]|解析\s*[:：]|提示\s*[:：])",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate

    first_nonempty = ""
    for line in text.split("\n"):
        current = line.strip()
        if current:
            first_nonempty = current
            break
    if not first_nonempty:
        first_nonempty = text

    first_nonempty = re.sub(r"(?is)^(question|题目)\s*[:：]\s*", "", first_nonempty).strip()
    first_nonempty = re.split(
        r"(?is)\b(choices?|answerindex|answer|hint|lecture|solution)\b\s*:|"
        r"(选项|答案|解析|提示)\s*[:：]",
        first_nonempty,
        maxsplit=1,
    )[0].strip()
    return first_nonempty[:260]


ROUND_REF_PATTERN = re.compile(r"第\s*([0-9一二三四五六七八九十两]{1,4})\s*题", re.IGNORECASE)
EN_ROUND_REF_PATTERN = re.compile(r"(?:question|q)\s*#?\s*([0-9]{1,4})", re.IGNORECASE)
CN_NUM_MAP = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _parse_cn_round_token(token: str) -> int:
    value = str(token or "").strip()
    if not value:
        return 0
    mapping = {
        "\u4e00": 1,
        "\u4e8c": 2,
        "\u4e24": 2,
        "\u4e09": 3,
        "\u56db": 4,
        "\u4e94": 5,
        "\u516d": 6,
        "\u4e03": 7,
        "\u516b": 8,
        "\u4e5d": 9,
        "\u5341": 10,
    }
    if value in mapping:
        return mapping[value]
    if "\u5341" not in value:
        return 0
    if value.startswith("\u5341"):
        return 10 + mapping.get(value[1:], 0)
    if value.endswith("\u5341"):
        return mapping.get(value[:-1], 0) * 10
    parts = value.split("\u5341", 1)
    return mapping.get(parts[0], 0) * 10 + mapping.get(parts[1], 0)


def _parse_round_token(token: str) -> int:
    value = str(token or "").strip()
    if not value:
        return 0
    if value.isdigit():
        return int(value)
    if "十" in value:
        left, right = value.split("十", 1)
        tens = CN_NUM_MAP.get(left, 1 if left == "" else 0)
        ones = CN_NUM_MAP.get(right, 0) if right else 0
        return tens * 10 + ones
    return CN_NUM_MAP.get(value, 0)


def _extract_referenced_round(
    *,
    user_question: str,
    rewrite_result: dict[str, Any],
    history: list[dict[str, Any]],
) -> int:
    valid_rounds: set[int] = set()
    for row in history:
        try:
            valid_rounds.add(int(row.get("round_num", 0)))
        except (TypeError, ValueError):
            continue

    ref_rounds = rewrite_result.get("referenced_rounds", []) if isinstance(rewrite_result, dict) else []
    if isinstance(ref_rounds, list):
        for item in ref_rounds:
            try:
                value = int(item)
            except (TypeError, ValueError):
                continue
            if value in valid_rounds:
                return value

    # Robust digit patterns (e.g. "第1题", "1题"), independent from locale-encoded patterns.
    digit_patterns = [
        re.compile(r"\u7b2c\s*([0-9]{1,4})\s*\u9898", re.IGNORECASE),
        re.compile(r"\b([0-9]{1,4})\s*\u9898", re.IGNORECASE),
    ]
    for pattern in digit_patterns:
        match = pattern.search(user_question or "")
        if not match:
            continue
        try:
            value = int(match.group(1))
        except (TypeError, ValueError):
            value = 0
        if value in valid_rounds:
            return value

    cn_patterns = [
        re.compile(r"\u7b2c\s*([\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341]{1,3})\s*\u9898"),
    ]
    for pattern in cn_patterns:
        match = pattern.search(user_question or "")
        if not match:
            continue
        value = _parse_cn_round_token(match.group(1))
        if value in valid_rounds:
            return value

    match = ROUND_REF_PATTERN.search(user_question or "")
    if match:
        value = _parse_round_token(match.group(1))
        if value in valid_rounds:
            return value

    match = EN_ROUND_REF_PATTERN.search(user_question or "")
    if match:
        value = _parse_round_token(match.group(1))
        if value in valid_rounds:
            return value

    return 0


def _parent_id_from_chunk_id(chunk_id: str) -> str:
    value = str(chunk_id or "").strip()
    if not value:
        return ""
    if value.startswith("rag:") or value.startswith("finetune:"):
        parts = value.split(":")
        if len(parts) >= 2:
            return f"{parts[0]}:{parts[1]}"
    return ""


def _extract_parent_ids_from_hits(hits: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for item in hits:
        if not isinstance(item, dict):
            continue
        parent_id = str(item.get("parent_id", "")).strip()
        if not parent_id:
            parent_id = _parent_id_from_chunk_id(str(item.get("chunk_id", "")))
        if parent_id and parent_id not in out:
            out.append(parent_id)
    return out


def _extract_parent_ids_from_anchor(anchor: dict[str, Any]) -> list[str]:
    out: list[str] = []
    metadata = anchor.get("metadata", {}) if isinstance(anchor.get("metadata"), dict) else {}
    data_labels = anchor.get("data_labels", {}) if isinstance(anchor.get("data_labels"), dict) else {}
    from_meta = metadata.get("retrieval_parent_ids", [])
    if isinstance(from_meta, list):
        for item in from_meta:
            value = str(item or "").strip()
            if value and value not in out:
                out.append(value)
    for item in _normalize_str_list(data_labels.get("parent_ids", [])):
        if item not in out:
            out.append(item)

    retrieval_indices = anchor.get("retrieval_indices", [])
    if isinstance(retrieval_indices, list):
        for item in retrieval_indices:
            parent_id = _parent_id_from_chunk_id(str(item or ""))
            if parent_id and parent_id not in out:
                out.append(parent_id)
    linked_parent_ids = metadata.get("linked_parent_ids", [])
    if isinstance(linked_parent_ids, list):
        for item in linked_parent_ids:
            value = str(item or "").strip()
            if value and value not in out:
                out.append(value)
    return out


def _normalize_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        raw = [str(item or "").strip() for item in value]
    elif isinstance(value, str):
        raw = [item.strip() for item in value.split(",")]
    else:
        raw = []
    out: list[str] = []
    for item in raw:
        if item and item not in out:
            out.append(item)
    return out


def _normalize_int_list(value: Any) -> list[int]:
    out: list[int] = []
    for item in _normalize_str_list(value):
        try:
            num = int(item)
        except (TypeError, ValueError):
            continue
        if num > 0 and num not in out:
            out.append(num)
    return out


def _extract_linked_rounds_from_row(row: dict[str, Any]) -> list[int]:
    metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
    data_labels = row.get("data_labels", {}) if isinstance(row.get("data_labels"), dict) else {}
    out = _normalize_int_list(row.get("related_round_nums", []))
    for item in _normalize_int_list(data_labels.get("related_round_nums", [])):
        if item not in out:
            out.append(item)
    for item in _normalize_int_list(metadata.get("linked_round_nums", [])):
        if item not in out:
            out.append(item)
    for item in _normalize_int_list(metadata.get("related_rounds", "")):
        if item not in out:
            out.append(item)
    return out


def _extract_parent_ids_from_row(row: dict[str, Any]) -> list[str]:
    metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
    data_labels = row.get("data_labels", {}) if isinstance(row.get("data_labels"), dict) else {}
    out = _normalize_str_list(metadata.get("retrieval_parent_ids", []))
    for item in _normalize_str_list(data_labels.get("parent_ids", [])):
        if item not in out:
            out.append(item)
    for item in _normalize_str_list(metadata.get("linked_parent_ids", [])):
        if item not in out:
            out.append(item)
    top_parent = str(metadata.get("retrieval_top_parent_id", "")).strip()
    if top_parent and top_parent not in out:
        out.append(top_parent)
    return out


def _build_followup_reference_context(
    *,
    anchor: dict[str, Any],
    anchor_round: int,
    linked_rounds: list[int],
    history_by_round: dict[int, dict[str, Any]],
) -> str:
    snippets: list[str] = []

    def _append_round(round_num: int, row: dict[str, Any]) -> None:
        question = str(row.get("question", "") or row.get("user_question", "")).strip()
        answer = str(row.get("system_response", "")).strip()
        question_type = str(row.get("question_type", "")).strip()
        need_type = str(row.get("need_type", "")).strip()
        if not (question or answer):
            return
        lines = [f"Round {round_num}"]
        if need_type:
            lines.append(f"intent: {need_type}")
        if question_type:
            lines.append(f"question_type: {question_type}")
        if question:
            lines.append(f"Q: {question}")
        if answer:
            lines.append(f"A: {answer[:260]}")
        snippets.append("\n".join(lines))

    if anchor:
        _append_round(anchor_round or int(anchor.get("round_num", 0) or 0), anchor)
    for linked_round in linked_rounds:
        row = history_by_round.get(linked_round)
        if not isinstance(row, dict):
            continue
        if anchor_round and linked_round == anchor_round:
            continue
        _append_round(linked_round, row)

    compact = "\n\n".join(snippets).strip()
    return compact[:1200]


def _clean_question_candidate(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if not value:
        return ""
    value = re.sub(r"(?is)^(question|题目)\s*[:：]\s*", "", value).strip()
    value = value.strip("\"'“”‘’[](){}<>")
    return value.strip()


def _looks_like_question_text(text: str) -> bool:
    value = str(text or "").strip()
    if len(value) < 8:
        return False
    if "?" in value or "？" in value:
        return True
    if re.search(r"(?i)\b[a-h]\s*[\.\)]\s*", value):
        return True
    if re.search(r"\bchoices?\b", value, re.IGNORECASE):
        return True
    return False


def _allow_direct_inference_without_retrieval(*, intent: str, question_type: str, user_question: str) -> bool:
    """For explicit objective questions, allow direct inference even when retrieval is weak."""
    normalized_intent = str(intent or "").strip().lower()
    normalized_qtype = str(question_type or "").strip().lower()
    if normalized_intent != "solve_question_rag":
        return False
    if normalized_qtype not in {"multiple_choice", "choice", "binary", "yes_no", "true_false"}:
        return False
    value = str(user_question or "").strip()
    if not value:
        return False
    # Typical explicit option pattern: A./B./C./D.
    if re.search(r"(?is)\b[a-d]\s*[\.\)]\s*.+\b[b-d]\s*[\.\)]\s*.+", value):
        return True
    # Standard objective question with question mark also acceptable.
    return ("?" in value) or ("？" in value)


def _extract_actual_question_for_retrieval(
    *,
    rewritten_question: str,
    anchor_question: str,
) -> str:
    rewritten = str(rewritten_question or "").strip()
    anchor = _clean_question_candidate(anchor_question)
    if not rewritten:
        return anchor

    wrapped_patterns = [
        re.compile(r"【\s*题目\s*[:：]\s*([^】]+)】", re.IGNORECASE),
        re.compile(r"\[\s*question\s*:\s*([^\]]+)\]", re.IGNORECASE),
    ]
    for pattern in wrapped_patterns:
        match = pattern.search(rewritten)
        if not match:
            continue
        candidate = _clean_question_candidate(match.group(1))
        if _looks_like_question_text(candidate):
            return candidate

    quoted_candidates: list[str] = []
    for pattern in (
        re.compile(r"[\"“”'‘’]([^\"“”'‘’]{8,1000})[\"“”'‘’]"),
        re.compile(r"[:：]\s*(.+)$"),
    ):
        for match in pattern.finditer(rewritten):
            candidate = _clean_question_candidate(match.group(1))
            if _looks_like_question_text(candidate):
                quoted_candidates.append(candidate)

    if quoted_candidates:
        quoted_candidates.sort(key=len, reverse=True)
        return quoted_candidates[0]

    if _looks_like_question_text(anchor):
        return anchor

    rewritten_clean = _clean_question_candidate(rewritten)
    if _looks_like_question_text(rewritten_clean):
        return rewritten_clean
    return anchor


def _extract_dataset_tags_from_row(row: dict[str, Any]) -> list[str]:
    metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
    data_labels = row.get("data_labels", {}) if isinstance(row.get("data_labels"), dict) else {}
    out = _normalize_str_list(row.get("shared_dataset_tags", []))
    for key in ("linked_dataset_tags", "dataset_tags"):
        for item in _normalize_str_list(metadata.get(key, [])):
            if item not in out:
                out.append(item)
    for key in ("retrieval_top_source_dataset", "retrieval_top_task"):
        value = str(metadata.get(key, "")).strip()
        if value and value not in out:
            out.append(value)
    for key in ("question_type", "need_type"):
        value = str(row.get(key, "")).strip()
        if value:
            tagged = f"{key}:{value}"
            if tagged not in out:
                out.append(tagged)
    for key in ("datasets", "tasks", "index_names"):
        for item in _normalize_str_list(data_labels.get(key, [])):
            if item not in out:
                out.append(item)
    return out


def _build_generate_query(base_query: str, constraints: dict[str, str]) -> str:
    parts: list[str] = []
    for key in ("category", "topic", "subject", "grade"):
        value = str(constraints.get(key, "")).strip()
        if not value:
            continue
        parts.append(value.replace("-", " "))
    compact = " ".join(parts).strip()
    if compact:
        return compact
    return str(base_query or "").strip()


def _compact_display_text(text: Any, *, limit: int = 220) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _extract_labeled_block(text: Any, labels: tuple[str, ...]) -> str:
    raw = str(text or "").replace("\r\n", "\n")
    if not raw.strip():
        return ""
    for label in labels:
        pattern = re.compile(
            rf"(?is)\b{re.escape(label)}\s*:\s*(.+?)(?=\n[A-Za-z][A-Za-z ]*:\s|\Z)"
        )
        match = pattern.search(raw)
        if match:
            return _compact_display_text(match.group(1))
    return ""


def _pick_first_non_empty(*values: Any) -> str:
    for item in values:
        value = str(item or "").strip()
        if value:
            return value
    return ""


def _select_retrieval_fallback_answer(state: GraphState) -> str:
    retrieval = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
    hits = retrieval.get("hits", []) if isinstance(retrieval.get("hits"), list) else []
    top_hit = hits[0] if hits and isinstance(hits[0], dict) else {}

    metadata_candidates: list[dict[str, Any]] = []
    for key in ("parent_metadata", "metadata", "chunk_metadata"):
        value = top_hit.get(key)
        if isinstance(value, dict):
            metadata_candidates.append(value)

    answer = ""
    answer_index = ""
    for meta in metadata_candidates:
        answer = _pick_first_non_empty(answer, meta.get("answer"), meta.get("answer_text"))
        answer_index = _pick_first_non_empty(answer_index, meta.get("answer_index"))
        if answer and answer_index:
            break

    history = state.get("history", []) if isinstance(state.get("history"), list) else []
    if not answer and history:
        target_round = _extract_referenced_round(
            user_question=state.get("user_question", ""),
            rewrite_result=state.get("rewrite_result", {}) if isinstance(state.get("rewrite_result"), dict) else {},
            history=history,
        )
        target = {}
        if target_round > 0:
            for item in history:
                try:
                    if int(item.get("round_num", 0)) == target_round:
                        target = item
                        break
                except (TypeError, ValueError):
                    continue
        if not target:
            target = history[-1]
        if isinstance(target, dict):
            answer = _pick_first_non_empty(answer, target.get("answer"), target.get("system_response"))

    evidence = _pick_first_non_empty(
        _extract_labeled_block(top_hit.get("parent_text", ""), ("Solution", "Lecture", "Context")),
        _extract_labeled_block(top_hit.get("chunk_text", ""), ("Solution", "Lecture", "Context")),
        _compact_display_text(top_hit.get("chunk_text", "")),
        _compact_display_text(top_hit.get("text", "")),
    )

    intent = str(state.get("intent", "")).strip()
    if intent == "generate_question_rag":
        return (
            "当前生成模型暂时不可用，已命中相关题目样例。"
            + (f" 可参考的题干片段：{evidence}" if evidence else "")
        )

    if answer:
        answer_line = f"根据已命中的检索结果，答案是：{answer}。"
        if answer_index and answer_index not in {"-1", ""}:
            answer_line += f" 参考选项序号：{answer_index}。"
        if evidence and answer.lower() not in evidence.lower():
            answer_line += f"\n依据：{evidence}"
        answer_line += "\n说明：当前模型推理服务暂时不可用，本次先返回检索兜底结果。"
        return answer_line

    if evidence:
        return (
            "当前模型推理服务暂时不可用，我先返回检索到的关键信息："
            f"{evidence}\n说明：这是基于检索结果生成的兜底答复。"
        )
    return ""


def _build_public_exception_message(state: GraphState) -> str:
    intent = str(state.get("intent", "")).strip()
    if intent == "generate_question_rag":
        return "当前出题服务暂时不可用，请稍后重试。"
    return "系统暂时不可用，请稍后重试。"


class GraphNodes:
    def __init__(
        self,
        *,
        route_engine: RouteDecisionEngine | None = None,
        context_store: ContextStore | None = None,
        retriever: Retriever | None = None,
        model_service: ModelInferenceService | None = None,
        fallback_service: AgentFallbackService | None = None,
    ) -> None:
        self.route_engine = route_engine or RouteDecisionEngine()
        self.context_store = context_store or ContextStore()
        self.retriever = retriever or Retriever()
        self.model_service = model_service or ModelInferenceService()
        self.fallback_service = fallback_service or AgentFallbackService()
        self.settings = get_settings()

    def start(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        session_id = (state.get("session_id") or "").strip() or f"session-{uuid.uuid4().hex[:12]}"
        user_question = (state.get("user_question") or "").strip()
        history_records = self.context_store.get_session_turns(session_id=session_id)
        history = [record.model_dump(mode="json") for record in history_records]
        next_round_num = (max((record.round_num for record in history_records), default=0) + 1)
        timing = _ensure_timing(state, turn_started_at=node_started)
        timing = _record_node_timing(
            state={**state, "timing": timing},
            node_name="Start",
            node_started=node_started,
        )

        return {
            **state,
            "session_id": session_id,
            "user_question": user_question,
            "timestamp_ms": int(time.time() * 1000),
            "history": history,
            "next_round_num": next_round_num,
            "status": "running",
            "trace": _append_trace(state, "Start"),
            "timing": timing,
        }

    def route_judgment(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        history = state.get("history", [])
        last_user = history[-1]["user_question"] if history else ""
        last_answer = history[-1]["system_response"] if history else ""
        request = RouteRequest(
            user_question=state.get("user_question", ""),
            session_id=state.get("session_id", ""),
            round_num=state.get("next_round_num", 1),
            last_user_question=last_user,
            last_assistant_answer=last_answer,
            recent_rounds=history[-3:],
        )
        decision = self.route_engine.route(request)
        route_data = decision.model_dump(mode="json")
        timing = _record_node_timing(
            state,
            node_name="RouteJudgment",
            node_started=node_started,
            milestone_key="time_to_route_ms",
        )
        route_data["elapsed_ms"] = timing.get("node_elapsed_ms", {}).get("RouteJudgment", 0.0)
        next_state: GraphState = {
            **state,
            "route": route_data,
            "intent": route_data.get("intent", "unknown"),
            "need_type": route_data.get("need_type", "unknown"),
            "question_type": route_data.get("question_type", "unknown"),
            "rewritten_question": route_data.get("rewritten_query", ""),
            "fallback_scene": route_data.get("fallback_scene", ""),
            "trace": _append_trace(state, "RouteJudgment"),
            "timing": timing,
        }
        return next_state

    def rewrite(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        history_records = [ContextTurnRecord.model_validate(item) for item in state.get("history", [])]
        result = rewrite_question(
            intent=state.get("intent", ""),
            need_type=state.get("need_type", ""),
            user_question=state.get("user_question", ""),
            history=history_records,
        )
        rewrite_data = {
            "success": result.success,
            "rewritten_question": result.rewritten_question,
            "requires_clarification": result.requires_clarification,
            "clarification_prompt": result.clarification_prompt,
            "referenced_rounds": result.referenced_rounds,
            "reason": result.reason,
        }
        timing = _record_node_timing(state, node_name="Rewrite", node_started=node_started)
        next_state: GraphState = {
            **state,
            "rewrite_result": rewrite_data,
            "rewritten_question": result.rewritten_question,
            "trace": _append_trace(state, "Rewrite"),
            "timing": timing,
        }
        if not result.success:
            next_state["fallback_scene"] = "rewrite_fail"
            next_state["fallback_context"] = {"reason": result.reason}
        return next_state

    def retrieval(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        rewritten_query = str(state.get("rewritten_question") or state.get("user_question", "") or "")
        retrieval_query = rewritten_query
        intent = state.get("intent", "")
        effective_intent = intent
        effective_need_type = str(state.get("need_type", "") or "")
        history = state.get("history", []) if isinstance(state.get("history"), list) else []
        history_by_round: dict[int, dict[str, Any]] = {}
        for row in history:
            if not isinstance(row, dict):
                continue
            try:
                round_num = int(row.get("round_num", 0))
            except (TypeError, ValueError):
                continue
            if round_num > 0:
                history_by_round[round_num] = row

        context_payload = _history_context_payload(history)
        question_type = str(state.get("question_type", "") or "").strip().lower()
        retrieval_question_type = question_type
        top_k = max(5, int(self.settings.retrieval_top_k))
        if question_type in {"multiple_choice", "choice", "binary", "yes_no", "true_false"}:
            top_k = max(top_k, 15)
        elif question_type in {"reasoning_reading", "reasoning"}:
            top_k = max(top_k, 10)

        anchor_round = 0
        anchor: dict[str, Any] = {}
        anchor_parent_ids: list[str] = []
        anchor_linked_rounds: list[int] = []
        followup_hint_text = str(state.get("user_question", "") or "").lower()
        inferred_ref_round = _extract_referenced_round(
            user_question=state.get("user_question", ""),
            rewrite_result={},
            history=history,
        )
        followup_hint_detected = (
            inferred_ref_round > 0
            and any(
                token in followup_hint_text
                for token in ("上一题", "第一题", "第二题", "why", "explain", "解释", "为什么", "that question", "previous")
            )
        )
        if inferred_ref_round > 0:
            followup_hint_detected = True
        if effective_intent != "follow_up_with_coreference" and followup_hint_detected:
            effective_intent = "follow_up_with_coreference"
            effective_need_type = "need3"
            if not state.get("rewritten_question"):
                rewritten_query = str(state.get("user_question", "") or "")

        if effective_intent == "follow_up_with_coreference":
            rewrite_result = state.get("rewrite_result", {})
            target_round = _extract_referenced_round(
                user_question=state.get("user_question", ""),
                rewrite_result=rewrite_result if isinstance(rewrite_result, dict) else {},
                history=history,
            )
            if target_round > 0:
                anchor_round = target_round
                anchor = dict(history_by_round.get(target_round, {}))
            if not anchor and history:
                anchor = dict(history[-1]) if isinstance(history[-1], dict) else {}
                try:
                    anchor_round = int(anchor.get("round_num", 0))
                except (TypeError, ValueError):
                    anchor_round = 0

            anchor_question = str(anchor.get("question", "") or anchor.get("user_question", "")).strip()
            anchor_qtype = str(anchor.get("question_type", "")).strip().lower()
            anchor_parent_ids = _extract_parent_ids_from_anchor(anchor)
            for parent_id in _extract_parent_ids_from_row(anchor):
                if parent_id not in anchor_parent_ids:
                    anchor_parent_ids.append(parent_id)
            anchor_linked_rounds = _extract_linked_rounds_from_row(anchor)
            for linked_round in anchor_linked_rounds:
                row = history_by_round.get(linked_round, {})
                for parent_id in _extract_parent_ids_from_row(row):
                    if parent_id not in anchor_parent_ids:
                        anchor_parent_ids.append(parent_id)

            if anchor_qtype and retrieval_question_type in {"other", "reasoning_reading", "reasoning"}:
                retrieval_question_type = anchor_qtype
            retrieval_query = _extract_actual_question_for_retrieval(
                rewritten_question=rewritten_query,
                anchor_question=anchor_question,
            ) or retrieval_query
            top_k = max(top_k, 12)

        started = time.perf_counter()
        retrieval_result: dict[str, Any] = {}
        generate_filter: dict[str, Any] | None = None
        generate_constraints: dict[str, str] = {}

        if effective_intent == "generate_question_rag":
            hint_model_client = getattr(self.route_engine, "route_client", None)
            generate_filter = build_metadata_filter(
                intent=effective_intent,
                need_type=effective_need_type,
                user_question=str(state.get("user_question", "")),
                rewritten_question=str(state.get("rewritten_question", "")),
                context_data=context_payload,
                use_model=True,
                model_client=hint_model_client,
            )
            generate_constraints = {
                key: str(value).strip()
                for key, value in (generate_filter or {}).items()
                if key in {"grade", "subject", "topic", "category"} and isinstance(value, str) and str(value).strip()
            }
            retrieval_query = _build_generate_query(retrieval_query, generate_constraints)
            # Generate only needs a small set of exemplars; stop once we have 2.
            top_k = 2

        # For follow-up questions, use context labels (parent ids / linked rounds) to run focused parent retrieval.
        if effective_intent == "follow_up_with_coreference" and anchor_parent_ids:
            focused = self.retriever.retrieve_focused_with_policy(
                query=retrieval_query,
                parent_ids=anchor_parent_ids,
                top_k=min(max(8, top_k), 16),
                question_type=retrieval_question_type,
            )
            retrieval_result = focused
            retrieval_result["focused_round"] = anchor_round
            retrieval_result["focused_parent_ids"] = anchor_parent_ids
            retrieval_result["linked_round_nums"] = anchor_linked_rounds

        if not retrieval_result:
            retrieval_result = self.retriever.retrieve_with_policy(
                query=retrieval_query,
                top_k=top_k,
                threshold=0.0,
                metadata_filter=generate_filter,
                intent=effective_intent,
                need_type=effective_need_type,
                question_type=retrieval_question_type,
                rewritten_question=state.get("rewritten_question", ""),
                context_data=context_payload,
            )
            if effective_intent == "generate_question_rag":
                hits_for_generate = retrieval_result.get("hits", []) if isinstance(retrieval_result.get("hits"), list) else []
                if len(hits_for_generate) < 2 and isinstance(generate_filter, dict) and generate_filter:
                    relax_order = ("category", "topic", "subject", "grade")
                    best_result = retrieval_result
                    best_hits = hits_for_generate
                    relaxed_filter = dict(generate_filter)
                    for key in relax_order:
                        if key not in relaxed_filter:
                            continue
                        relaxed_filter = {k: v for k, v in relaxed_filter.items() if k != key}
                        trial = self.retriever.retrieve_with_policy(
                            query=retrieval_query,
                            top_k=top_k,
                            threshold=0.0,
                            metadata_filter=relaxed_filter,
                            intent=effective_intent,
                            need_type=effective_need_type,
                            question_type=retrieval_question_type,
                            rewritten_question=state.get("rewritten_question", ""),
                            context_data=context_payload,
                        )
                        trial_hits = trial.get("hits", []) if isinstance(trial.get("hits"), list) else []
                        if len(trial_hits) > len(best_hits):
                            best_result = trial
                            best_hits = trial_hits
                            best_result["generate_filter_relaxed_by"] = key
                        if len(trial_hits) >= 2:
                            best_result = trial
                            best_result["generate_filter_relaxed_by"] = key
                            break
                    retrieval_result = best_result
        retrieval_result["query_used"] = retrieval_query
        retrieval_result["question_type_used"] = retrieval_question_type
        if effective_intent == "generate_question_rag":
            retrieval_result["generate_constraints"] = generate_constraints
            retrieval_result["generate_filter_used"] = generate_filter or {}
        retrieval_profile = (
            retrieval_result.get("retrieval_profile", {})
            if isinstance(retrieval_result.get("retrieval_profile"), dict)
            else {}
        )
        retrieval_elapsed_ms = round(float(retrieval_profile.get("vector_query_elapsed_ms", 0.0) or 0.0), 3)
        retrieval_result["retrieval_elapsed_ms"] = retrieval_elapsed_ms
        retrieval_result["elapsed_ms"] = retrieval_elapsed_ms
        retrieval_result["node_elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        policy = retrieval_result.get("policy", {})
        action = policy.get("action", "reject")
        if action in {"fallback", "reject"} and _allow_direct_inference_without_retrieval(
            intent=effective_intent,
            question_type=retrieval_question_type,
            user_question=str(state.get("user_question", "")),
        ):
            policy["action"] = "answer"
            policy["override_reason"] = "objective_question_direct_inference"
            action = "answer"
            retrieval_result["policy"] = policy
        timing = _record_node_timing(
            state,
            node_name="Retrieval",
            node_started=node_started,
            milestone_key="time_to_retrieval_ms",
        )

        next_state: GraphState = {
            **state,
            "intent": effective_intent,
            "need_type": effective_need_type,
            "retrieval": retrieval_result,
            "trace": _append_trace(state, "Retrieval"),
            "timing": timing,
        }
        if action == "fallback":
            raw_candidates = retrieval_result.get("hits", [])[:3]
            clean_candidates: list[dict[str, Any]] = []
            for item in raw_candidates:
                if not isinstance(item, dict):
                    continue
                text = _candidate_question_only(item.get("text", ""))
                if not text:
                    continue
                clean_candidates.append(
                    {
                        "question": text,
                        "score": item.get("score", 0.0),
                        "chunk_id": item.get("chunk_id", ""),
                    }
                )
            next_state["fallback_scene"] = "retrieval_fuzzy"
            next_state["fallback_context"] = {
                "candidates": clean_candidates,
            }
        elif action == "reject":
            next_state["reject_text"] = policy.get("reject_text", STANDARD_REJECT_TEXT)
        return next_state

    def inference(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        intent = state.get("intent", "solve_question_rag")
        history = state.get("history", [])
        retrieval_obj = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
        retrieval_hits = retrieval_obj.get("hits", [])
        query_text = state.get("rewritten_question") or state.get("user_question", "")

        payload: dict[str, Any]
        if intent == "solve_question_rag":
            payload = {
                "user_question": state.get("user_question", ""),
                "rewritten_question": query_text,
                "question_type": state.get("question_type", ""),
                "retrieved_context": "\n\n".join(hit.get("text", "") for hit in retrieval_hits[:3]),
            }
        elif intent == "follow_up_with_coreference":
            rewrite_result = state.get("rewrite_result", {})
            target = {}
            target_round = _extract_referenced_round(
                user_question=state.get("user_question", ""),
                rewrite_result=rewrite_result if isinstance(rewrite_result, dict) else {},
                history=history if isinstance(history, list) else [],
            )
            if target_round > 0:
                for item in history:
                    try:
                        if int(item.get("round_num", 0)) == target_round:
                            target = item
                            break
                    except (TypeError, ValueError):
                        continue
            if not target and history:
                target = history[-1]
            payload = {
                "reference_target": {
                    "round_num": target.get("round_num", ""),
                    "question": target.get("question", target.get("user_question", "")),
                    "answer_solution": f"{target.get('answer', '')} {target.get('solution', target.get('system_response', ''))}".strip(),
                },
                "rewritten_question": query_text,
                "retrieved_context": "\n\n".join(hit.get("text", "") for hit in retrieval_hits[:3]),
            }
        elif intent == "generate_question_rag":
            route = state.get("route", {})
            retrieval_obj = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
            constraints = retrieval_obj.get("generate_constraints", {})
            merged_conditions: dict[str, Any] = {}
            if isinstance(route.get("metadata_hints", {}), dict):
                merged_conditions.update(route.get("metadata_hints", {}))
            if isinstance(constraints, dict):
                for key in ("grade", "subject", "topic", "category"):
                    value = constraints.get(key)
                    if isinstance(value, str) and value.strip():
                        merged_conditions[key] = value.strip()
            payload = {
                "user_question": state.get("user_question", ""),
                "conditions": merged_conditions,
                "retrieved_questions": [
                    {"question": hit.get("text", ""), "score": hit.get("score", 0.0)}
                    for hit in retrieval_hits[:5]
                ],
            }
        else:
            payload = {
                "user_question": state.get("user_question", ""),
                "retrieved_context": "\n\n".join(hit.get("text", "") for hit in retrieval_hits[:3]),
            }

        prompt = build_prompt({"intent": intent, "payload": payload})
        model_started = time.perf_counter()
        try:
            max_tokens = max(64, int(self.settings.max_model_output_tokens))
            temperature = max(0.0, float(self.settings.model_temperature))
            inference_resp = self.model_service.execute(
                ModelInferenceRequest(prompt=prompt, max_length=max_tokens, temperature=temperature)
            ).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001
            fallback_answer = _select_retrieval_fallback_answer(state)
            if fallback_answer:
                inference_resp = {
                    "code": 200,
                    "message": "模型推理服务暂时不可用，已切换为检索兜底回答。",
                    "inference_result": fallback_answer,
                    "error": str(exc),
                    "degraded": True,
                    "backend": "retrieval_fallback",
                }
            else:
                inference_resp = {
                    "code": 500,
                    "message": "Model inference failed.",
                    "inference_result": "",
                    "error": str(exc),
                }
        if int(inference_resp.get("code", 500) or 500) != 200:
            fallback_answer = _select_retrieval_fallback_answer(state)
            if fallback_answer:
                inference_resp = {
                    **inference_resp,
                    "code": 200,
                    "message": "模型推理服务暂时不可用，已切换为检索兜底回答。",
                    "inference_result": fallback_answer,
                    "degraded": True,
                    "backend": "retrieval_fallback",
                }
        inference_resp["elapsed_ms"] = round((time.perf_counter() - model_started) * 1000.0, 3)
        timing = _record_node_timing(state, node_name="Inference", node_started=node_started)

        next_state: GraphState = {
            **state,
            "prompt": prompt,
            "inference": inference_resp,
            "trace": _append_trace(state, "Inference"),
            "timing": timing,
        }
        if inference_resp.get("code") == 200:
            next_state["final_response"] = inference_resp.get("inference_result", "")
            next_state["timing"] = _mark_milestone_now(timing, "time_to_final_response_ms")
        else:
            next_state["error"] = inference_resp.get("error", "inference_failed")
        return next_state

    def agent_fallback(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        scene = state.get("fallback_scene") or "route_fuzzy"
        response = mcp_agent_fallback(
            {
                "scene": scene,
                "user_question": state.get("user_question", ""),
                "context": state.get("fallback_context", {}),
            },
            service=self.fallback_service,
        )
        timing = _record_node_timing(state, node_name="AgentFallback", node_started=node_started)
        timing = _mark_milestone_now(timing, "time_to_final_response_ms")
        return {
            **state,
            "final_response": response.get("fallback_content", ""),
            "trace": _append_trace(state, "AgentFallback"),
            "timing": timing,
        }

    def reject(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        timing = _record_node_timing(state, node_name="Reject", node_started=node_started)
        timing = _mark_milestone_now(timing, "time_to_final_response_ms")
        return {
            **state,
            "final_response": state.get("reject_text", STANDARD_REJECT_TEXT),
            "trace": _append_trace(state, "Reject"),
            "timing": timing,
        }

    def exception(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        timing = _record_node_timing(state, node_name="Exception", node_started=node_started)
        timing = _mark_milestone_now(timing, "time_to_final_response_ms")
        return {
            **state,
            "final_response": _build_public_exception_message(state),
            "trace": _append_trace(state, "Exception"),
            "timing": timing,
        }

    def end(self, state: GraphState) -> GraphState:
        node_started = time.perf_counter()
        session_id = state.get("session_id", "")
        round_num = int(state.get("next_round_num", 1))
        now_ms = int(state.get("timestamp_ms", int(time.time() * 1000)))
        query_text = state.get("rewritten_question") or state.get("user_question", "")
        context_id = self.context_store.context_id(session_id, round_num)
        timing = _ensure_timing(state)
        milestones = timing.get("milestones_ms", {})
        history = state.get("history", []) if isinstance(state.get("history"), list) else []
        history_by_round: dict[int, dict[str, Any]] = {}
        for row in history:
            if not isinstance(row, dict):
                continue
            try:
                hist_round = int(row.get("round_num", 0))
            except (TypeError, ValueError):
                continue
            if hist_round > 0:
                history_by_round[hist_round] = row

        retrieval_raw = state.get("retrieval")
        retrieval_obj = retrieval_raw if isinstance(retrieval_raw, dict) else {}
        retrieval_hits = retrieval_obj.get("hits", []) if isinstance(retrieval_obj.get("hits"), list) else []
        retrieval_indices = [item.get("chunk_id", "") for item in retrieval_hits if item.get("chunk_id")]
        retrieval_parent_ids = _extract_parent_ids_from_hits(retrieval_hits)
        top_hit = retrieval_hits[0] if isinstance(retrieval_hits, list) and retrieval_hits else {}
        top_meta = top_hit.get("metadata", {}) if isinstance(top_hit, dict) and isinstance(top_hit.get("metadata"), dict) else {}
        top_raw_id = str(top_meta.get("raw_id", "")).strip()
        top_record_id = str(top_meta.get("record_id", "")).strip()
        top_source_dataset = str(top_meta.get("source_dataset", "")).strip()
        top_task = str(top_meta.get("task", "")).strip()
        top_index_name = str(top_hit.get("index_name", "")).strip() if isinstance(top_hit, dict) else ""
        top_parent_id = str(top_hit.get("parent_id", "")).strip() if isinstance(top_hit, dict) else ""
        if not top_parent_id:
            top_parent_id = _parent_id_from_chunk_id(str(top_hit.get("chunk_id", ""))) if isinstance(top_hit, dict) else ""
        retrieval_index_names = _normalize_str_list(
            [
                str(item.get("index_name", "")).strip()
                for item in retrieval_hits
                if isinstance(item, dict) and str(item.get("index_name", "")).strip()
            ]
        )
        rewrite_data = state.get("rewrite_result", {})
        ref_rounds = rewrite_data.get("referenced_rounds", []) if isinstance(rewrite_data, dict) else []
        resolved_ref_round = _extract_referenced_round(
            user_question=state.get("user_question", ""),
            rewrite_result=rewrite_data if isinstance(rewrite_data, dict) else {},
            history=history,
        )

        related_rounds: set[int] = {round_num}
        if resolved_ref_round > 0:
            related_rounds.add(resolved_ref_round)
        focused_round = retrieval_obj.get("focused_round")
        if isinstance(focused_round, int) and focused_round > 0:
            related_rounds.add(focused_round)
        for item in _normalize_int_list(retrieval_obj.get("linked_round_nums", [])):
            related_rounds.add(item)

        current_parent_ids = _normalize_str_list(retrieval_parent_ids + ([top_parent_id] if top_parent_id else []))
        if current_parent_ids:
            current_parent_set = set(current_parent_ids)
            for hist_round, row in history_by_round.items():
                row_parent_ids = set(_extract_parent_ids_from_row(row))
                if current_parent_set & row_parent_ids:
                    related_rounds.add(hist_round)

        # Transitive closure on linked rounds so linked contexts become mutually connected.
        expanded = True
        while expanded:
            expanded = False
            snapshot = list(related_rounds)
            for rel_round in snapshot:
                row = history_by_round.get(rel_round)
                if not isinstance(row, dict):
                    continue
                for linked_round in _extract_linked_rounds_from_row(row):
                    if linked_round > 0 and linked_round not in related_rounds:
                        related_rounds.add(linked_round)
                        expanded = True

        linked_round_nums = sorted(num for num in related_rounds if num > 0)
        linked_context_ids = [self.context_store.context_id(session_id, num) for num in linked_round_nums]

        shared_dataset_tags_set: set[str] = set()
        shared_parent_ids_set: set[str] = set(current_parent_ids)
        current_row_like = {
            "need_type": state.get("intent", ""),
            "question_type": state.get("question_type", ""),
            "shared_dataset_tags": [],
            "metadata": {
                "retrieval_top_source_dataset": top_source_dataset,
                "retrieval_top_task": top_task,
                "linked_dataset_tags": [],
                "dataset_tags": [],
            },
            "data_labels": {
                "datasets": [top_source_dataset] if top_source_dataset else [],
                "tasks": [top_task] if top_task else [],
                "index_names": retrieval_index_names,
            },
        }
        shared_dataset_tags_set.update(_extract_dataset_tags_from_row(current_row_like))
        for rel_round in linked_round_nums:
            if rel_round == round_num:
                continue
            row = history_by_round.get(rel_round)
            if not isinstance(row, dict):
                continue
            shared_dataset_tags_set.update(_extract_dataset_tags_from_row(row))
            shared_parent_ids_set.update(_extract_parent_ids_from_row(row))

        shared_dataset_tags = sorted(tag for tag in shared_dataset_tags_set if tag)
        shared_parent_ids = sorted(pid for pid in shared_parent_ids_set if pid)

        data_labels = {
            "context_id": context_id,
            "intent": state.get("intent", ""),
            "question_type": state.get("question_type", ""),
            "task": top_task,
            "retrieval_mode": retrieval_obj.get("mode", ""),
            "index_names": retrieval_index_names,
            "datasets": [top_source_dataset] if top_source_dataset else [],
            "tasks": [top_task] if top_task else [],
            "parent_ids": shared_parent_ids[:12],
            "related_round_nums": linked_round_nums,
        }

        metadata = {
            "route_reason": state.get("route", {}).get("reason", ""),
            "route_confidence": state.get("route", {}).get("confidence", 0.0),
            "intent": state.get("intent", ""),
            "legacy_need_type": state.get("need_type", ""),
            "context_id": context_id,
            "retrieval_mode": retrieval_obj.get("mode", ""),
            "retrieval_index_names": retrieval_index_names,
            "retrieval_top_task": top_task,
            "linked_round_nums": linked_round_nums,
            "linked_context_ids": linked_context_ids,
            "linked_dataset_tags": shared_dataset_tags,
            "linked_parent_ids": shared_parent_ids[:12],
        }
        if isinstance(milestones, dict):
            metadata["time_to_route_ms"] = milestones.get("time_to_route_ms")
            metadata["time_to_retrieval_ms"] = milestones.get("time_to_retrieval_ms")
            metadata["time_to_final_response_ms"] = milestones.get("time_to_final_response_ms")
        if resolved_ref_round > 0:
            metadata["resolved_reference_round"] = resolved_ref_round
        if retrieval_parent_ids:
            metadata["retrieval_parent_ids"] = retrieval_parent_ids[:8]
        if top_parent_id:
            metadata["retrieval_top_parent_id"] = top_parent_id
        if top_raw_id:
            metadata["retrieval_top_raw_id"] = top_raw_id
        if isinstance(top_meta, dict):
            metadata["retrieval_top_source_dataset"] = top_source_dataset
            metadata["retrieval_top_record_id"] = top_record_id

        record = ContextTurnRecord(
            session_id=session_id,
            round_num=round_num,
            timestamp_ms=now_ms,
            context_id=context_id,
            user_question=state.get("user_question", "") or "",
            system_response=state.get("final_response", "") or "",
            need_type=state.get("intent", "") or "",
            question_type=state.get("question_type", "") or "",
            question=query_text,
            answer=str(top_meta.get("answer", "")).strip(),
            solution=str(top_hit.get("chunk_text", "") or top_hit.get("text", "")).strip()[:600] if isinstance(top_hit, dict) else "",
            retrieval_indices=retrieval_indices,
            related_round_nums=linked_round_nums,
            related_context_ids=linked_context_ids,
            shared_dataset_tags=shared_dataset_tags,
            data_labels=data_labels,
            rewritten_question=state.get("rewritten_question", "") or "",
            reference_round=(resolved_ref_round if resolved_ref_round > 0 else (int(ref_rounds[0]) if ref_rounds else None)),
            agent_trace=" -> ".join(state.get("trace", [])),
            metadata=metadata,
        )
        try:
            self.context_store.save_turn(record)
            for linked_round in linked_round_nums:
                if linked_round == round_num:
                    continue
                linked_record = self.context_store.get_turn(session_id, linked_round)
                if linked_record is None:
                    continue
                linked_record.context_id = linked_record.context_id or self.context_store.context_id(session_id, linked_round)
                linked_record.related_round_nums = sorted(
                    set(linked_record.related_round_nums) | set(linked_round_nums) | {linked_round}
                )
                linked_record.related_context_ids = [
                    self.context_store.context_id(session_id, num) for num in linked_record.related_round_nums
                ]
                linked_record.shared_dataset_tags = sorted(
                    set(linked_record.shared_dataset_tags) | set(shared_dataset_tags)
                )
                linked_labels = dict(linked_record.data_labels or {})
                linked_labels["context_id"] = linked_record.context_id
                linked_labels["related_round_nums"] = linked_record.related_round_nums
                linked_labels["task"] = linked_labels.get("task", "") or top_task
                linked_labels["retrieval_mode"] = linked_labels.get("retrieval_mode", "") or retrieval_obj.get("mode", "")
                linked_labels["index_names"] = _normalize_str_list(linked_labels.get("index_names", [])) or retrieval_index_names
                linked_labels["datasets"] = _normalize_str_list(linked_labels.get("datasets", []))
                if top_source_dataset and top_source_dataset not in linked_labels["datasets"]:
                    linked_labels["datasets"].append(top_source_dataset)
                linked_labels["tasks"] = _normalize_str_list(linked_labels.get("tasks", []))
                if top_task and top_task not in linked_labels["tasks"]:
                    linked_labels["tasks"].append(top_task)
                linked_labels["parent_ids"] = _normalize_str_list(linked_labels.get("parent_ids", []))
                for parent_id in shared_parent_ids[:12]:
                    if parent_id not in linked_labels["parent_ids"]:
                        linked_labels["parent_ids"].append(parent_id)
                linked_record.data_labels = linked_labels

                linked_meta = dict(linked_record.metadata or {})
                linked_meta["context_id"] = linked_record.context_id
                linked_meta["linked_round_nums"] = linked_record.related_round_nums
                linked_meta["linked_context_ids"] = linked_record.related_context_ids
                linked_meta["linked_dataset_tags"] = linked_record.shared_dataset_tags
                linked_parent_ids = _normalize_str_list(linked_meta.get("linked_parent_ids", []))
                for parent_id in shared_parent_ids[:12]:
                    if parent_id not in linked_parent_ids:
                        linked_parent_ids.append(parent_id)
                linked_meta["linked_parent_ids"] = linked_parent_ids
                if top_source_dataset and not str(linked_meta.get("retrieval_top_source_dataset", "")).strip():
                    linked_meta["retrieval_top_source_dataset"] = top_source_dataset
                if top_task and not str(linked_meta.get("retrieval_top_task", "")).strip():
                    linked_meta["retrieval_top_task"] = top_task
                linked_record.metadata = linked_meta
                self.context_store.update_turn(linked_record)
        except Exception as exc:  # noqa: BLE001
            timing = _record_node_timing(
                state={**state, "timing": timing},
                node_name="End",
                node_started=node_started,
                milestone_key="total_turn_elapsed_ms",
            )
            return {
                **state,
                "status": "failed",
                "error": f"context_save_failed:{exc}",
                "trace": _append_trace(state, "End"),
                "timing": timing,
            }

        timing = _record_node_timing(
            state={**state, "timing": timing},
            node_name="End",
            node_started=node_started,
            milestone_key="total_turn_elapsed_ms",
        )
        return {
            **state,
            "status": "completed",
            "trace": _append_trace(state, "End"),
            "timing": timing,
        }
