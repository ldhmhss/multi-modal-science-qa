from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    session_id: str
    user_question: str
    timestamp_ms: int

    history: list[dict[str, Any]]
    next_round_num: int

    route: dict[str, Any]
    intent: str
    need_type: str
    question_type: str

    rewritten_question: str
    rewrite_result: dict[str, Any]

    retrieval: dict[str, Any]
    prompt: str
    inference: dict[str, Any]

    fallback_scene: str
    fallback_context: dict[str, Any]
    reject_text: str

    final_response: str
    status: str
    error: str
    trace: list[str]
    timing: dict[str, Any]
