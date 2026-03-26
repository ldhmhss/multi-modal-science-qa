from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FallbackScene = Literal["route_fuzzy", "rewrite_fail", "retrieval_fuzzy"]
RetrievalAction = Literal["answer", "fallback", "reject"]


class AgentFallbackRequest(BaseModel):
    scene: FallbackScene
    user_question: str
    context: dict[str, Any] = Field(default_factory=dict)


class AgentFallbackResponse(BaseModel):
    code: int
    message: str
    fallback_content: str | None = None
    error: str | None = None

    @classmethod
    def success(cls, fallback_content: str, message: str = "Agent fallback succeeded.") -> "AgentFallbackResponse":
        return cls(code=200, message=message, fallback_content=fallback_content)

    @classmethod
    def internal_error(cls, message: str, error: str | None = None) -> "AgentFallbackResponse":
        return cls(code=500, message=message, error=error)


class RetrievalPolicyDecision(BaseModel):
    action: RetrievalAction
    max_score: float
    fuzzy_low: float
    fuzzy_high: float
    reject_reason: str = ""
    reject_text: str = ""
