from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IntentType = Literal[
    "solve_question_rag",
    "follow_up_with_coreference",
    "generate_question_rag",
    "other",
    "unknown",
]
QuestionType = Literal[
    "multiple_choice",
    "binary",
    "yes_no",
    "true_false",
    "reasoning_reading",
    "other",
    "unknown",
]
# Backward compatibility alias.
NeedType = IntentType


class RouteRequest(BaseModel):
    user_question: str
    session_id: str = ""
    round_num: int = 0
    last_user_question: str = ""
    last_assistant_answer: str = ""
    recent_rounds: list[dict] = Field(default_factory=list)


class RouteDecision(BaseModel):
    intent: IntentType
    need_type: str = "unknown"
    question_type: QuestionType
    confidence: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)

    requires_context: bool = False
    needs_context_resolution: bool = False
    needs_rewrite: bool = False
    rewritten_query: str = ""
    fallback_needed: bool = False
    fallback_scene: str = ""
    reason: str = ""

    metadata_hints: dict[str, str] = Field(default_factory=dict)
