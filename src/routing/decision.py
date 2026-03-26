from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from src.config import get_settings
from src.inference import LocalModelClient
from src.retrieval.metadata_filter import extract_metadata_entities
from src.schemas import IntentType, QuestionType, RouteDecision, RouteRequest

VALID_INTENTS: set[str] = {
    "solve_question_rag",
    "follow_up_with_coreference",
    "generate_question_rag",
    "other",
}
VALID_QUESTION_TYPES: set[str] = {
    "multiple_choice",
    "binary",
    "yes_no",
    "true_false",
    "reasoning_reading",
    "other",
}
COREFERENCE_TOKENS = (
    "上一题",
    "上一道题",
    "上一道",
    "前一题",
    "前面那题",
    "刚才那题",
    "这道题",
    "这题",
    "这个答案",
    "这个解析",
    "previous question",
    "last question",
    "question from one turn ago",
    "question from two turns ago",
)
CHAT_TOKENS = (
    "你是谁",
    "你能做什么",
    "介绍一下你自己",
    "你好",
    "嗨",
    "谢谢",
    "hello",
    "who are you",
    "what can you do",
    "thank you",
)
FOLLOWUP_HINT_TOKENS = (
    "为什么这个答案",
    "再解释",
    "不理解",
    "看不懂",
    "previous question",
    "last question",
    "question from two turns ago",
    "what was the answer to",
    "上一题",
    "上一道题",
    "前一题",
)

SYSTEM_PROMPT = """
你是教育路由分类器。请根据用户当前输入与历史对话，返回一个JSON对象。
只输出JSON，不要markdown，不要解释。

JSON字段要求：
{
  "question_type": "multiple_choice|binary|reasoning_reading|other",
  "intent": "solve_question_rag|follow_up_with_coreference|generate_question_rag|other",
  "needs_context_resolution": true/false,
  "rewritten_query": "string",
  "confidence": 0.0,
  "score_breakdown": {
    "solve_question_rag": 0.0,
    "follow_up_with_coreference": 0.0,
    "generate_question_rag": 0.0,
    "other": 0.0
  },
  "reason_short": "string"
}

规则：
1) question_type
- multiple_choice: 出现A/B/C/D、选项、choices/options等结构
- binary: 是/否与true/false统一为二分类判断题
- reasoning_reading: 需要阅读理解、推理、计算，且无选项结构
- other: 其他

2) intent
- solve_question_rag: 用户希望解题/答题
- follow_up_with_coreference: 用户使用“上一题/这题/这个/它/那个”等指代，必须结合历史才能完整理解
- generate_question_rag: 用户要求按条件生成题目
- other: 其他

3) needs_context_resolution
- 仅当 intent=follow_up_with_coreference 且确实需要历史时为true

4) rewritten_query
- 当 needs_context_resolution=true 时，改写为完整问题；否则回传原问题
""".strip()


@dataclass(slots=True)
class DecisionThresholds:
    min_confidence: float = 0.45
    min_margin: float = 0.10


@dataclass(slots=True)
class _RouteResult:
    intent: IntentType
    question_type: QuestionType
    confidence: float
    margin: float
    score_breakdown: dict[str, float]
    needs_context_resolution: bool
    rewritten_query: str
    reason: str
    metadata_hints: dict[str, str]


def _top_two(scores: dict[str, float]) -> tuple[tuple[str, float], tuple[str, float]]:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return ("unknown", 0.0), ("unknown", 0.0)
    if len(ranked) == 1:
        return ranked[0], ("unknown", 0.0)
    return ranked[0], ranked[1]


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    candidate = (text or "").strip()
    if not candidate:
        return None

    try:
        payload = json.loads(candidate)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", candidate)
    if not match:
        return None

    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _normalize_intent(value: str) -> IntentType:
    normalized = (value or "").strip().lower()
    aliases = {
        "follow_up": "follow_up_with_coreference",
        "solve": "solve_question_rag",
        "generate": "generate_question_rag",
    }
    mapped = aliases.get(normalized, normalized)
    if mapped in VALID_INTENTS:
        return mapped  # type: ignore[return-value]
    return "unknown"


def _normalize_question_type(value: str) -> QuestionType:
    normalized = (value or "").strip().lower()
    aliases = {
        "mcq": "multiple_choice",
        "multiple-choice": "multiple_choice",
        "multiple choice": "multiple_choice",
        "yes/no": "binary",
        "true/false": "binary",
        "yes_no": "binary",
        "true_false": "binary",
        "reading_reasoning": "reasoning_reading",
    }
    mapped = aliases.get(normalized, normalized)
    if mapped in VALID_QUESTION_TYPES:
        return mapped  # type: ignore[return-value]
    return "unknown"


def _clamp_score(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(1.0, score))


def _intent_to_legacy_need(intent: str) -> str:
    mapping = {
        "solve_question_rag": "need1",
        "follow_up_with_coreference": "need3",
        "generate_question_rag": "need4",
    }
    return mapping.get(intent, "unknown")


def _extract_metadata_hints(
    text: str,
    *,
    route_client: LocalModelClient | None = None,
) -> dict[str, str]:
    parsed = extract_metadata_entities(
        text or "",
        use_model=route_client is not None and route_client.mode != "stub",
        model_client=route_client,
    )
    hints: dict[str, str] = {}
    for key in ("grade", "subject", "topic", "category"):
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            hints[key] = value.strip()
    return hints


def _default_score_breakdown(intent: str, confidence: float) -> dict[str, float]:
    keys = [
        "solve_question_rag",
        "follow_up_with_coreference",
        "generate_question_rag",
        "other",
    ]
    base = max(0.0, min(1.0, confidence))
    rest = max(0.0, 1.0 - base)
    per_other = rest / (len(keys) - 1)
    scores = {item: per_other for item in keys}
    if intent in scores:
        scores[intent] = base
    return scores


def _parse_score_breakdown(raw: Any) -> dict[str, float]:
    keys = [
        "solve_question_rag",
        "follow_up_with_coreference",
        "generate_question_rag",
        "other",
    ]
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, float] = {}
    for key in keys:
        if key in raw:
            parsed[key] = _clamp_score(raw.get(key), default=0.0)
    return parsed


def _classify_question_type_by_rules(text: str) -> QuestionType:
    value = (text or "").strip()
    lowered = value.lower()
    if not value:
        return "unknown"

    # yes/no interrogatives (e.g., "Does the Earth orbit the Sun?")
    if ("?" in value or "？" in value) and re.match(
        r"^\s*(is|are|am|was|were|do|does|did|can|could|will|would|should|has|have|had|may|might|must)\b",
        lowered,
    ):
        return "binary"

    # yes/no variants with numeric options (e.g., "0.no 1.yes")
    if re.search(r"(0\.\s*(no|yes|否|是)\s*1\.\s*(yes|no|是|否)|1\.\s*(no|yes|否|是)\s*0\.\s*(yes|no|是|否))", lowered):
        return "binary"

    # true/false variants with numeric options (e.g., "0.true 1.false")
    if re.search(r"(0\.\s*(true|false)\s*1\.\s*(false|true)|1\.\s*(true|false)\s*0\.\s*(false|true))", lowered):
        return "binary"

    # Implicit multiple-choice pattern: "Which of these ... ? option1, option2, option3, option4"
    comma_count = value.count(",") + value.count("，")
    if (
        ("which of these" in lowered or "which one" in lowered or "下列" in value or "哪一项" in value)
        and ("?" in value or "？" in value)
        and comma_count >= 2
    ):
        return "multiple_choice"

    if re.search(r"(a[\.\)]\s*.+b[\.\)]\s*.+c[\.\)]\s*.+d[\.\)]|choices?:|options?:|选项|哪一项)", lowered):
        return "multiple_choice"
    if re.search(r"(true\s*or\s*false|判断正误|对错|true/false)", lowered):
        return "binary"
    if re.search(r"(yes\s*or\s*no|是或否|是否|对不对)", lowered):
        return "binary"
    if "?" in lowered or "？" in lowered:
        return "reasoning_reading"
    return "other"


def _has_explicit_coreference(text: str) -> bool:
    value = (text or "").strip()
    lowered = value.lower()
    if not value:
        return False
    return any(_contains_hint_token(value, lowered, token) for token in COREFERENCE_TOKENS)


def _looks_like_standalone_question(text: str) -> bool:
    value = (text or "").strip()
    lowered = value.lower()
    if not value:
        return False
    qtype = _classify_question_type_by_rules(value)
    if qtype in {"multiple_choice", "binary", "reasoning_reading"}:
        return True
    return bool(re.search(r"(a[\.\)]|0\.\s*|1\.\s*|choices?:|options?:|\?|？)", lowered))


def _classify_intent_by_rules(text: str, has_history: bool) -> IntentType:
    value = (text or "").strip()
    lowered = value.lower()
    if not value:
        return "unknown"

    if any(_contains_hint_token(value, lowered, token) for token in CHAT_TOKENS):
        return "other"

    if re.search(r"(生成题|出题|来一道题|来几道题|generate.*question|create.*question)", lowered):
        return "generate_question_rag"

    if has_history and _has_explicit_coreference(value):
        return "follow_up_with_coreference"

    if has_history and _looks_like_followup_explain(value):
        return "follow_up_with_coreference"

    return "solve_question_rag"


def _looks_like_chat(text: str) -> bool:
    value = (text or "").strip()
    lowered = value.lower()
    if not value:
        return False
    return any(_contains_hint_token(value, lowered, token) for token in CHAT_TOKENS)


def _looks_like_followup_explain(text: str) -> bool:
    value = (text or "").strip()
    lowered = value.lower()
    if not value:
        return False
    return any(_contains_hint_token(value, lowered, token) for token in FOLLOWUP_HINT_TOKENS)


def _contains_hint_token(raw_text: str, lowered_text: str, token: str) -> bool:
    token_value = (token or "").strip()
    if not token_value:
        return False
    if token_value.isascii():
        return bool(re.search(rf"\b{re.escape(token_value.lower())}\b", lowered_text))
    return token_value in raw_text


class RouteDecisionEngine:
    """Route decision engine aligned with run_eval.py intent schema."""

    def __init__(
        self,
        thresholds: DecisionThresholds | None = None,
        route_client: LocalModelClient | None = None,
    ) -> None:
        settings = get_settings()
        self.thresholds = thresholds or DecisionThresholds(
            min_confidence=settings.route_min_confidence,
            min_margin=settings.route_min_margin,
        )
        route_timeout_seconds = max(0.05, float(settings.route_timeout_ms) / 1000.0)
        self.route_client = route_client or LocalModelClient(
            mode=settings.model_inference_mode,
            api_timeout_seconds=route_timeout_seconds,
        )

    @staticmethod
    def _build_route_prompt(request: RouteRequest) -> str:
        history_lines: list[str] = []
        if request.recent_rounds:
            for item in request.recent_rounds[-3:]:
                if not isinstance(item, dict):
                    continue
                user_question = str(item.get("user_question", "")).strip()
                system_response = str(item.get("system_response", "")).strip()
                if user_question:
                    history_lines.append(f"用户: {user_question}")
                if system_response:
                    history_lines.append(f"助手: {system_response}")
        if request.last_user_question:
            history_lines.append(f"最近一轮用户: {request.last_user_question}")
        if request.last_assistant_answer:
            history_lines.append(f"最近一轮助手: {request.last_assistant_answer}")

        payload = {
            "history": history_lines,
            "user_input": request.user_question,
        }
        return f"{SYSTEM_PROMPT}\n\n输入JSON:\n{json.dumps(payload, ensure_ascii=False)}"

    def _route_by_llm(self, request: RouteRequest) -> _RouteResult | None:
        prompt = self._build_route_prompt(request)
        output = self.route_client.generate(prompt=prompt, max_length=450, temperature=0.0)
        payload = _extract_first_json_object(output.text)
        if payload is None:
            return None

        intent = _normalize_intent(str(payload.get("intent", "")))
        question_type = _normalize_question_type(str(payload.get("question_type", "")))
        rule_question_type = _classify_question_type_by_rules(request.user_question)
        if question_type == "unknown":
            question_type = rule_question_type
        # Prefer deterministic numeric binary patterns over noisy LLM choice classification.
        if (
            question_type == "multiple_choice"
            and rule_question_type == "binary"
        ):
            question_type = rule_question_type

        confidence = _clamp_score(payload.get("confidence"), default=0.0)
        score_breakdown = _parse_score_breakdown(payload.get("score_breakdown"))
        if not score_breakdown:
            score_breakdown = _default_score_breakdown(intent, confidence)
        (top_intent, top_score), (_, second_score) = _top_two(score_breakdown)
        if intent == "unknown":
            intent = _normalize_intent(top_intent)
        if intent != "unknown":
            confidence = max(confidence, score_breakdown.get(intent, 0.0))

        rewritten_query = str(payload.get("rewritten_query", request.user_question)).strip()
        if not rewritten_query:
            rewritten_query = request.user_question
        needs_context_resolution = bool(payload.get("needs_context_resolution", False))
        reason_short = str(payload.get("reason_short", "")).strip()
        reason = f"llm_api={output.backend}"
        if reason_short:
            reason = f"{reason};{reason_short}"

        return _RouteResult(
            intent=intent,
            question_type=question_type,
            confidence=round(float(confidence), 4),
            margin=round(float(top_score - second_score), 4),
            score_breakdown=score_breakdown,
            needs_context_resolution=needs_context_resolution,
            rewritten_query=rewritten_query,
            reason=reason,
            metadata_hints=_extract_metadata_hints(
                request.user_question or "",
                route_client=self.route_client,
            ),
        )

    @staticmethod
    def _route_by_rules(request: RouteRequest) -> _RouteResult:
        has_history = bool(request.last_user_question or request.last_assistant_answer or request.recent_rounds)
        intent = _classify_intent_by_rules(request.user_question, has_history)
        question_type = _classify_question_type_by_rules(request.user_question)
        needs_context_resolution = intent == "follow_up_with_coreference"
        confidence = 0.62 if intent != "unknown" else 0.35
        scores = _default_score_breakdown(intent, confidence)
        (top_intent, top_score), (_, second_score) = _top_two(scores)
        margin = top_score - second_score

        return _RouteResult(
            intent=intent,
            question_type=question_type,
            confidence=round(confidence, 4),
            margin=round(float(margin), 4),
            score_breakdown=scores,
            needs_context_resolution=needs_context_resolution,
            rewritten_query=(request.user_question or "").strip(),
            reason="rule_router_applied",
            metadata_hints=_extract_metadata_hints(request.user_question or ""),
        )

    def route(self, request: RouteRequest) -> RouteDecision:
        has_history = bool(request.last_user_question or request.last_assistant_answer or request.recent_rounds)
        llm_error = ""
        llm_result: _RouteResult | None = None
        try:
            llm_result = self._route_by_llm(request)
        except Exception as exc:  # noqa: BLE001
            llm_error = str(exc)

        result = llm_result or self._route_by_rules(request)
        reason = result.reason

        if _looks_like_chat(request.user_question):
            result.intent = "other"
            result.question_type = "other"
            result.needs_context_resolution = False
            result.rewritten_query = (request.user_question or "").strip()
            result.confidence = max(result.confidence, 0.85)
            result.margin = max(result.margin, 0.2)
            result.score_breakdown = _default_score_breakdown("other", result.confidence)
            reason = f"{reason};intent_override=chat_other"

        explicit_coref = _has_explicit_coreference(request.user_question)
        if (
            has_history
            and explicit_coref
            and _looks_like_followup_explain(request.user_question)
            and result.intent in {"solve_question_rag", "other"}
        ):
            result.intent = "follow_up_with_coreference"
            result.needs_context_resolution = True
            result.confidence = max(result.confidence, 0.78)
            result.margin = max(result.margin, 0.12)
            result.score_breakdown = _default_score_breakdown("follow_up_with_coreference", result.confidence)
            reason = f"{reason};intent_override=followup_with_history"

        if (
            result.intent == "follow_up_with_coreference"
            and has_history
            and not explicit_coref
            and _looks_like_standalone_question(request.user_question)
        ):
            result.intent = "solve_question_rag"
            result.needs_context_resolution = False
            result.confidence = max(result.confidence, 0.72)
            result.margin = max(result.margin, 0.12)
            result.score_breakdown = _default_score_breakdown("solve_question_rag", result.confidence)
            reason = f"{reason};intent_override=standalone_question_guard"

        if llm_result is None:
            if llm_error:
                reason = f"{reason};llm_fallback_error={llm_error}"
            elif self.route_client.mode != "stub":
                reason = f"{reason};llm_fallback=invalid_response"

        fallback_needed = (
            result.confidence < self.thresholds.min_confidence
            or result.margin < self.thresholds.min_margin
        )
        fallback_scene = "route_fuzzy" if fallback_needed else ""

        if result.intent == "follow_up_with_coreference" and not has_history:
            fallback_needed = True
            fallback_scene = "route_fuzzy"
            reason = f"{reason};follow_up_without_history"

        needs_context_resolution = result.needs_context_resolution or (
            result.intent == "follow_up_with_coreference"
        )
        needs_rewrite = bool(
            result.intent == "follow_up_with_coreference"
            and needs_context_resolution
            and has_history
            and not fallback_needed
        )
        requires_context = result.intent == "follow_up_with_coreference"

        return RouteDecision(
            intent=result.intent,
            need_type=_intent_to_legacy_need(result.intent),
            question_type=result.question_type,
            confidence=result.confidence,
            score_breakdown=result.score_breakdown,
            requires_context=requires_context,
            needs_context_resolution=needs_context_resolution,
            needs_rewrite=needs_rewrite,
            rewritten_query=result.rewritten_query,
            fallback_needed=fallback_needed,
            fallback_scene=fallback_scene,
            reason=reason + (";fallback=route_fuzzy" if fallback_needed else ""),
            metadata_hints=result.metadata_hints,
        )


def route_decision(request: RouteRequest) -> RouteDecision:
    return RouteDecisionEngine().route(request)
