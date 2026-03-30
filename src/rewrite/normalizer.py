from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.config import get_settings
from src.inference import LocalModelClient
from src.rewrite.validator import validate_rewrite
from src.schemas import ContextTurnRecord

PREVIOUS_QUESTION_TOKENS = (
    "上一题",
    "上一道题",
    "上题",
    "前一题",
    "前面那题",
    "刚才那题",
    "previous question",
    "last question",
    "question from one turn ago",
    "question from two turns ago",
)
CURRENT_QUESTION_TOKENS = (
    "这道题",
    "这题",
    "that question",
    "this question",
)
GENERIC_COREF_TOKENS = (
    "这个答案",
    "这个解析",
    "它",
    "那个",
    "this one",
    "that one",
)
COREF_TOKENS = PREVIOUS_QUESTION_TOKENS + CURRENT_QUESTION_TOKENS + GENERIC_COREF_TOKENS

FOLLOWUP_STOPWORDS = {
    "答案",
    "解释",
    "解析",
    "为什么",
    "这样",
    "这样子",
    "这题",
    "这道题",
    "上一题",
    "上一道题",
    "上题",
    "前一题",
    "that",
    "this",
    "question",
    "answer",
    "why",
    "because",
}


@dataclass(slots=True)
class RewriteResult:
    success: bool
    rewritten_question: str
    requires_clarification: bool
    clarification_prompt: str
    referenced_rounds: list[int] = field(default_factory=list)
    reason: str = ""


def _default_clarification_prompt() -> str:
    return "我还无法唯一定位你指代的题目，请补充题干关键词或关键选项。"


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    candidate = (text or "").strip()
    if not candidate:
        return None
    try:
        loaded = json.loads(candidate)
        return loaded if isinstance(loaded, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", candidate)
    if not match:
        return None
    try:
        loaded = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _intent_from_need_type(need_type: str | None) -> str:
    mapping = {
        "need1": "solve_question_rag",
        "need2": "solve_question_rag",
        "need3": "follow_up_with_coreference",
        "need4": "generate_question_rag",
    }
    return mapping.get((need_type or "").strip().lower(), "other")


def _to_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return default


def _looks_incomplete_query(question: str) -> bool:
    value = str(question or "").strip().lower()
    if not value:
        return True
    patterns = [
        r"^(答案|answer)\s*[？?]?$",
        r"^(为什么|why)\s*[？?]?$",
        r"^(解释一下|explain)\s*[？?]?$",
    ]
    return any(re.fullmatch(pattern, value) for pattern in patterns)


def _history_payload(history: list[ContextTurnRecord]) -> list[dict[str, Any]]:
    return [
        {
            "round_num": int(item.round_num),
            "user_question": item.user_question,
            "question": item.question,
            "answer": item.answer,
            "solution": item.solution,
            "system_response": item.system_response,
        }
        for item in history[-8:]
    ]


def _rewrite_prompt(question: str, history: list[ContextTurnRecord]) -> str:
    payload = {
        "current_question": question,
        "history_turns": _history_payload(history),
    }
    return (
        "你是代指重写器。只输出JSON，不要markdown。\n"
        "输出字段: success, rewritten_question, requires_clarification, clarification_prompt, referenced_rounds, reason。\n"
        "规则: 如果能唯一定位代指则success=true并给完整问题；不能则success=false并给澄清问题。\n"
        f"输入JSON:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _rewrite_by_api(question: str, history: list[ContextTurnRecord]) -> tuple[RewriteResult | None, str]:
    settings = get_settings()
    timeout_seconds = max(0.05, float(settings.rewrite_timeout_ms) / 1000.0)
    client = LocalModelClient(
        mode=settings.model_inference_mode,
        api_timeout_seconds=timeout_seconds,
    )
    prompt = _rewrite_prompt(question, history)
    try:
        output = client.generate(prompt=prompt, max_length=480, temperature=0.0)
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)

    payload = _extract_first_json_object(output.text)
    if payload is None:
        return None, "invalid_json_response"

    success = _to_bool(payload.get("success"), default=False)
    rewritten_question = str(payload.get("rewritten_question", question)).strip() or question.strip()
    requires_clarification = _to_bool(payload.get("requires_clarification"), default=not success)
    clarification_prompt = str(payload.get("clarification_prompt", "")).strip()
    reason = str(payload.get("reason", "")).strip()
    if requires_clarification and "关键词" not in clarification_prompt:
        clarification_prompt = _default_clarification_prompt()

    rounds_raw = payload.get("referenced_rounds", [])
    valid_rounds = {int(item.round_num) for item in history}
    referenced_rounds: list[int] = []
    if isinstance(rounds_raw, list):
        for item in rounds_raw:
            try:
                value = int(item)
            except (TypeError, ValueError):
                continue
            if value in valid_rounds:
                referenced_rounds.append(value)
    referenced_rounds = sorted(set(referenced_rounds))

    if success:
        validation = validate_rewrite(rewritten_question)
        if not validation.valid:
            return RewriteResult(
                success=False,
                rewritten_question=rewritten_question,
                requires_clarification=True,
                clarification_prompt=_default_clarification_prompt(),
                referenced_rounds=referenced_rounds,
                reason=f"rewrite_validation_failed:{validation.reason}",
            ), ""

    reason_prefix = f"rewrite_llm_api={output.backend}"
    return RewriteResult(
        success=success,
        rewritten_question=rewritten_question,
        requires_clarification=requires_clarification,
        clarification_prompt=clarification_prompt,
        referenced_rounds=referenced_rounds,
        reason=f"{reason_prefix};{reason}" if reason else reason_prefix,
    ), ""


def _contains_token(text: str, token: str) -> bool:
    value = str(text or "")
    token_value = str(token or "").strip()
    if not token_value:
        return False
    if token_value.isascii():
        return bool(re.search(rf"\b{re.escape(token_value.lower())}\b", value.lower()))
    return token_value in value


def _contains_any_token(text: str, tokens: tuple[str, ...]) -> bool:
    return any(_contains_token(text, token) for token in tokens)


def _contains_coref_hint(question: str) -> bool:
    value = str(question or "")
    if _contains_any_token(value, COREF_TOKENS):
        return True
    return bool(
        re.search(
            r"上一(?:道)?题|这(?:道)?题|那(?:道)?题|\b(previous question|last question|this question|that question)\b",
            value,
            flags=re.IGNORECASE,
        )
    )


def _extract_previous_keywords(question: str) -> list[str]:
    value = str(question or "")
    patterns = [
        r"上一(?:道)?([\u4e00-\u9fa5A-Za-z0-9]{1,24})题",
        r"上一个([\u4e00-\u9fa5A-Za-z0-9]{1,24})题",
        r"previous\s+([a-z0-9][a-z0-9 _\-]{1,40})\s+question",
        r"([A-Za-z][A-Za-z0-9 _\-]{2,80})\s*(?:这题|这道题|that question|this question)",
    ]
    out: list[str] = []
    for pattern in patterns:
        flags = re.IGNORECASE if ("previous" in pattern or "question" in pattern) else 0
        for match in re.finditer(pattern, value, flags=flags):
            keyword = str(match.group(1) or "").strip().lower()
            if keyword and keyword not in out:
                out.append(keyword)
    return out


def _extract_signal_terms(text: str) -> list[str]:
    value = str(text or "").strip()
    if not value:
        return []
    out: list[str] = []

    for term in re.findall(r"[a-zA-Z][a-zA-Z0-9_\-]{2,}", value.lower()):
        if term in FOLLOWUP_STOPWORDS:
            continue
        if term not in out:
            out.append(term)

    for term in re.findall(r"[\u4e00-\u9fff]{2,}", value):
        cleaned = term.strip()
        if not cleaned or cleaned in FOLLOWUP_STOPWORDS:
            continue
        if cleaned not in out:
            out.append(cleaned)
    return out


def _history_row_text(row: ContextTurnRecord) -> str:
    return " ".join(
        [
            str(row.user_question or ""),
            str(row.question or ""),
            str(row.answer or ""),
            str(row.solution or ""),
            str(row.system_response or ""),
        ]
    ).lower()


def _history_row_question_text(row: ContextTurnRecord) -> str:
    return " ".join([str(row.user_question or ""), str(row.question or "")]).lower()


def _history_row_match_score(row: ContextTurnRecord, terms: list[str]) -> int:
    if not terms:
        return 0
    user_q = str(row.user_question or "").lower()
    canonical_q = str(row.question or "").lower()
    q_text = _history_row_question_text(row)
    all_text = _history_row_text(row)
    score = 0
    for term in terms:
        token = str(term or "").strip().lower()
        if not token:
            continue
        if token in user_q:
            score += 4
            continue
        if token in canonical_q:
            score += 2
            continue
        if token in q_text:
            score += 3
            continue
        if token in all_text:
            score += 1
    return score


def _choose_previous_anchor_row(question: str, history: list[ContextTurnRecord]) -> ContextTurnRecord | None:
    if not history:
        return None

    lowered = str(question or "").lower()
    if re.search(r"\bquestion from two turns ago\b|上上题|上上道题|前两题", lowered):
        return history[-2] if len(history) >= 2 else history[-1]

    explicit_keywords = _extract_previous_keywords(question)
    terms = _extract_signal_terms(" ".join(explicit_keywords)) if explicit_keywords else []
    if not terms:
        terms = _extract_signal_terms(question)

    best_row: ContextTurnRecord | None = None
    best_score = 0
    for row in reversed(history):
        score = _history_row_match_score(row, terms)
        if score > best_score:
            best_score = score
            best_row = row
    if best_row is not None and best_score > 0:
        return best_row

    if re.search(r"\b(last question|previous question)\b|上一题|上一道题|上题|前一题", lowered):
        return history[-1]
    return history[-1]


def _question_from_row(row: ContextTurnRecord | None) -> str:
    if row is None:
        return ""
    return str(row.question or row.user_question or "").strip()


def _build_ref_block(anchor: str) -> str:
    return f"【题干：{anchor}】"


def _replace_previous_reference(text: str, anchor: str) -> tuple[str, bool]:
    rewritten = str(text or "")
    ref = _build_ref_block(anchor)
    replaced = False

    keyword_pattern = r"上一(?:道)?[\u4e00-\u9fa5A-Za-z0-9]{1,24}题"
    rewritten_next, count = re.subn(keyword_pattern, ref, rewritten)
    if count > 0:
        rewritten = rewritten_next
        replaced = True

    plain_pattern = r"上一(?:道)?题|上题|前一题|前面那题|刚才那题"
    rewritten_next, count = re.subn(plain_pattern, ref, rewritten)
    if count > 0:
        rewritten = rewritten_next
        replaced = True

    english_pattern = r"\b(previous question|last question|question from (?:one|two) turns ago)\b"
    rewritten_next, count = re.subn(english_pattern, ref, rewritten, flags=re.IGNORECASE)
    if count > 0:
        rewritten = rewritten_next
        replaced = True

    return rewritten, replaced


def _replace_tokens(text: str, tokens: tuple[str, ...], replacement: str) -> tuple[str, bool]:
    rewritten = str(text or "")
    replaced = False
    for token in tokens:
        token_value = str(token or "").strip()
        if not token_value:
            continue
        if token_value.isascii():
            pattern = re.compile(rf"\b{re.escape(token_value)}\b", flags=re.IGNORECASE)
            rewritten_next, count = pattern.subn(replacement, rewritten)
            if count > 0:
                rewritten = rewritten_next
                replaced = True
            continue
        if token_value in rewritten:
            rewritten = rewritten.replace(token_value, replacement)
            replaced = True
    return rewritten, replaced


def _rule_based_rewrite(question: str, history: list[ContextTurnRecord]) -> RewriteResult:
    value = str(question or "").strip()
    if not history:
        return RewriteResult(
            success=False,
            rewritten_question=value,
            requires_clarification=True,
            clarification_prompt=_default_clarification_prompt(),
            reason="history_empty",
        )

    previous_row = _choose_previous_anchor_row(value, history)
    if previous_row is None:
        return RewriteResult(
            success=False,
            rewritten_question=value,
            requires_clarification=True,
            clarification_prompt=_default_clarification_prompt(),
            reason="history_anchor_missing",
        )

    previous_anchor = _question_from_row(previous_row)
    if not previous_anchor:
        return RewriteResult(
            success=False,
            rewritten_question=value,
            requires_clarification=True,
            clarification_prompt=_default_clarification_prompt(),
            reason="history_anchor_empty",
        )

    rewritten = value
    referenced_rounds: list[int] = []
    rewritten, replaced_previous = _replace_previous_reference(rewritten, previous_anchor)
    if replaced_previous:
        referenced_rounds.append(int(previous_row.round_num))

    if _contains_any_token(rewritten, CURRENT_QUESTION_TOKENS):
        rewritten, replaced_current = _replace_tokens(
            rewritten,
            CURRENT_QUESTION_TOKENS,
            _build_ref_block(previous_anchor),
        )
        if replaced_current:
            referenced_rounds.append(int(previous_row.round_num))

    rewritten, replaced_generic = _replace_tokens(rewritten, GENERIC_COREF_TOKENS, _build_ref_block(previous_anchor))
    if replaced_generic:
        referenced_rounds.append(int(previous_row.round_num))

    if rewritten == value and not _contains_coref_hint(value):
        return RewriteResult(
            success=False,
            rewritten_question=value,
            requires_clarification=True,
            clarification_prompt=_default_clarification_prompt(),
            reason="no_coref_token_found",
        )

    validation = validate_rewrite(rewritten)
    if not validation.valid:
        return RewriteResult(
            success=False,
            rewritten_question=rewritten,
            requires_clarification=True,
            clarification_prompt=_default_clarification_prompt(),
            referenced_rounds=sorted(set(referenced_rounds)),
            reason=f"rewrite_validation_failed:{validation.reason}",
        )

    return RewriteResult(
        success=True,
        rewritten_question=rewritten,
        requires_clarification=False,
        clarification_prompt="",
        referenced_rounds=sorted(set(referenced_rounds)),
        reason="rule_based_coref_rewrite_success",
    )


def rewrite_question(
    *,
    intent: str | None = None,
    need_type: str | None = None,
    user_question: str,
    history: list[ContextTurnRecord],
) -> RewriteResult:
    resolved_intent = (intent or "").strip() or _intent_from_need_type(need_type)
    question = (user_question or "").strip()

    if resolved_intent != "follow_up_with_coreference":
        if _looks_incomplete_query(question):
            return RewriteResult(
                success=False,
                rewritten_question=question,
                requires_clarification=True,
                clarification_prompt=_default_clarification_prompt(),
                reason="incomplete_query_without_context",
            )
        return RewriteResult(
            success=True,
            rewritten_question=question,
            requires_clarification=False,
            clarification_prompt="",
            reason="rewrite_not_required",
        )

    if not history:
        return RewriteResult(
            success=False,
            rewritten_question=question,
            requires_clarification=True,
            clarification_prompt=_default_clarification_prompt(),
            reason="follow_up_without_history",
        )

    rule_result = _rule_based_rewrite(question, history)
    if rule_result.success:
        return rule_result

    api_result, api_error = _rewrite_by_api(question, history)
    if api_result is not None:
        if api_result.success:
            return api_result
        if "关键词" not in str(api_result.clarification_prompt or ""):
            api_result.clarification_prompt = _default_clarification_prompt()
        if not api_result.referenced_rounds and rule_result.referenced_rounds:
            api_result.referenced_rounds = list(rule_result.referenced_rounds)
        if rule_result.reason:
            api_result.reason = f"{api_result.reason};rule_reason={rule_result.reason}"
        return api_result

    if api_error:
        rule_result.reason = f"{rule_result.reason};llm_fallback_error={api_error}"
    else:
        rule_result.reason = f"{rule_result.reason};llm_fallback=invalid_json_response"
    return rule_result
