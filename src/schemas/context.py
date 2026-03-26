from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ContextOperationType = Literal["get", "save", "update", "clean"]


class ContextTurnRecord(BaseModel):
    session_id: str
    round_num: int
    timestamp_ms: int
    context_id: str = ""

    user_question: str
    system_response: str = ""
    need_type: str = ""
    question_type: str = ""

    question: str = ""
    choices: list[str] = Field(default_factory=list)
    answer: str = ""
    solution: str = ""
    retrieval_indices: list[str] = Field(default_factory=list)
    related_round_nums: list[int] = Field(default_factory=list)
    related_context_ids: list[str] = Field(default_factory=list)
    shared_dataset_tags: list[str] = Field(default_factory=list)
    data_labels: dict[str, Any] = Field(default_factory=dict)

    rewritten_question: str = ""
    reference_round: int | None = None
    agent_trace: str = ""

    metadata: dict[str, Any] = Field(default_factory=dict)


class ContextOperationRequest(BaseModel):
    operation_type: ContextOperationType
    session_id: str
    context_data: ContextTurnRecord | dict[str, Any] | None = None
    round_num: int | None = None
    query_text: str | None = None
    expire_time: int = 3600
    top_k: int = 5
    threshold: float = 0.5


class ContextOperationResponse(BaseModel):
    code: int
    message: str
    data: dict[str, Any] | list[dict[str, Any]] | None = None
    error: str | None = None

    @classmethod
    def success(
        cls,
        *,
        message: str,
        data: dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> "ContextOperationResponse":
        return cls(code=200, message=message, data=data)

    @classmethod
    def bad_request(cls, message: str, error: str | None = None) -> "ContextOperationResponse":
        return cls(code=400, message=message, error=error)

    @classmethod
    def internal_error(cls, message: str, error: str | None = None) -> "ContextOperationResponse":
        return cls(code=500, message=message, error=error)
