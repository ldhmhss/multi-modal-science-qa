from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

NeedType = Literal["need1", "need2", "need3", "need4"]
IntentType = Literal[
    "solve_question_rag",
    "follow_up_with_coreference",
    "generate_question_rag",
    "other",
]


class PromptBuildRequest(BaseModel):
    intent: IntentType | None = None
    need_type: NeedType | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ModelInferenceRequest(BaseModel):
    prompt: str
    model_path: str | None = None
    max_length: int = 1024
    temperature: float = 0.3


class ModelInferenceResponse(BaseModel):
    code: int
    message: str
    inference_result: str | None = None
    error: str | None = None

    @classmethod
    def success(cls, result: str, message: str = "Model inference succeeded.") -> "ModelInferenceResponse":
        return cls(code=200, message=message, inference_result=result)

    @classmethod
    def bad_request(cls, message: str, error: str | None = None) -> "ModelInferenceResponse":
        return cls(code=400, message=message, error=error)

    @classmethod
    def internal_error(cls, message: str, error: str | None = None) -> "ModelInferenceResponse":
        return cls(code=500, message=message, error=error)
