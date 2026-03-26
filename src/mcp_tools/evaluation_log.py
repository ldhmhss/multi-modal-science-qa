from __future__ import annotations

import json
import time
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src.config import get_settings

LogType = Literal["normal", "error", "evaluation"]


class EvaluationLogRequest(BaseModel):
    module: str
    log_type: LogType
    content: str | dict[str, Any]
    timestamp: int = Field(default_factory=lambda: int(time.time() * 1000))
    session_id: str | None = None


class EvaluationLogResponse(BaseModel):
    code: int
    message: str
    error: str | None = None

    @classmethod
    def success(cls, message: str = "Evaluation log recorded.") -> "EvaluationLogResponse":
        return cls(code=200, message=message)

    @classmethod
    def bad_request(cls, message: str, error: str | None = None) -> "EvaluationLogResponse":
        return cls(code=400, message=message, error=error)

    @classmethod
    def internal_error(cls, message: str, error: str | None = None) -> "EvaluationLogResponse":
        return cls(code=500, message=message, error=error)


class EvaluationLogService:
    """Implementation of `mcp.evaluation.log`."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def execute(self, request: EvaluationLogRequest) -> EvaluationLogResponse:
        record = request.model_dump(mode="json")
        log_path = self.settings.evaluation_log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return EvaluationLogResponse.success()


def mcp_evaluation_log(
    request_payload: dict[str, Any] | EvaluationLogRequest,
    service: EvaluationLogService | None = None,
) -> dict[str, Any]:
    try:
        request = (
            request_payload
            if isinstance(request_payload, EvaluationLogRequest)
            else EvaluationLogRequest.model_validate(request_payload)
        )
    except ValidationError as exc:
        response = EvaluationLogResponse.bad_request(
            message="Evaluation log validation failed.",
            error=exc.json(),
        )
        return response.model_dump(mode="json")

    try:
        svc = service or EvaluationLogService()
        response = svc.execute(request)
    except Exception as exc:  # noqa: BLE001
        response = EvaluationLogResponse.internal_error(
            message="Evaluation log failed.",
            error=str(exc),
        )
    return response.model_dump(mode="json")
