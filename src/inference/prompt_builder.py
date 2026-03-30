from __future__ import annotations

from typing import Any

from src.schemas import PromptBuildRequest


def _join_lines(lines: list[str]) -> str:
    return "\n".join(line for line in lines if line is not None).strip()


def build_solve_prompt(payload: dict[str, Any]) -> str:
    user_question = str(payload.get("user_question", "")).strip()
    rewritten_question = str(payload.get("rewritten_question", "")).strip()
    retrieved_context = str(payload.get("retrieved_context", "")).strip()
    question_type = str(payload.get("question_type", "")).strip()
    return _join_lines(
        [
            f"[Question Type]: {question_type or 'unknown'}",
            f"[User Question]: {user_question}",
            f"[Rewritten Question]: {rewritten_question or user_question}",
            f"[RAG Retrieved Context]: {retrieved_context}",
            (
                "[Task]: Answer the user question using retrieved context first. "
                "If evidence is insufficient, state uncertainty explicitly and keep reasoning concise. "
                "Return only the final answer plus a short explanation, and avoid unnecessary extra text."
            ),
        ]
    )


def build_followup_prompt(payload: dict[str, Any]) -> str:
    rewritten_question = str(payload.get("rewritten_question", "")).strip()
    retrieved_context = str(payload.get("retrieved_context", "")).strip()
    reference_target = payload.get("reference_target", {}) or {}
    return _join_lines(
        [
            "[Intent]: follow_up_with_coreference",
            f"[Resolved Follow-up Question]: {rewritten_question}",
            f"[Reference Turn]: {reference_target}",
            f"[RAG Retrieved Context]: {retrieved_context}",
            (
                "[Task]: Use the rewritten question and reference turn to produce a coherent answer. "
                "Make the final response self-contained and concise."
            ),
        ]
    )


def build_generate_prompt(payload: dict[str, Any]) -> str:
    user_question = str(payload.get("user_question", "")).strip()
    retrieved_questions = payload.get("retrieved_questions", []) or []
    return _join_lines(
        [
            "[Intent]: generate_question_rag",
            f"[Generation Request]: {user_question}",
            f"[Retrieved Similar Questions]: {retrieved_questions}",
            (
                "[Task]: Generate one high-quality scientific practice question with options (if appropriate), "
                "standard answer, and short explanation. Output only one question set and keep the explanation brief."
            ),
        ]
    )


def build_other_prompt(payload: dict[str, Any]) -> str:
    user_question = str(payload.get("user_question", "")).strip()
    retrieved_context = str(payload.get("retrieved_context", "")).strip()
    return _join_lines(
        [
            "[Role]: 廖老师（科学问答助教）",
            "[Intent]: other",
            f"[User Question]: {user_question}",
            f"[RAG Retrieved Context]: {retrieved_context}",
            (
                "[Task]: Provide a safe and concise conversational answer in the same language as the user. "
                "If user asks identity/capability, briefly introduce yourself and what you can help with. "
                "If the question is unclear, ask for clarification."
            ),
        ]
    )


def _intent_from_need_type(need_type: str | None) -> str:
    mapping = {
        "need1": "solve_question_rag",
        "need2": "solve_question_rag",
        "need3": "follow_up_with_coreference",
        "need4": "generate_question_rag",
    }
    return mapping.get((need_type or "").strip().lower(), "other")


def _normalize_intent(request: PromptBuildRequest) -> str:
    raw_intent = (request.intent or "").strip()
    if raw_intent:
        return raw_intent
    return _intent_from_need_type(request.need_type)


def build_prompt(request: PromptBuildRequest | dict[str, Any]) -> str:
    req = request if isinstance(request, PromptBuildRequest) else PromptBuildRequest.model_validate(request)
    intent = _normalize_intent(req)
    if intent == "solve_question_rag":
        return build_solve_prompt(req.payload)
    if intent == "follow_up_with_coreference":
        return build_followup_prompt(req.payload)
    if intent == "generate_question_rag":
        return build_generate_prompt(req.payload)
    return build_other_prompt(req.payload)


# Backward compatible names.
def build_need1_prompt(payload: dict[str, Any]) -> str:
    return build_solve_prompt(payload)


def build_need2_prompt(payload: dict[str, Any]) -> str:
    return build_solve_prompt(payload)


def build_need3_prompt(payload: dict[str, Any]) -> str:
    return build_followup_prompt(payload)


def build_need4_prompt(payload: dict[str, Any]) -> str:
    return build_generate_prompt(payload)
