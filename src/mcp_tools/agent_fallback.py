from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from src.agent_fallback import AgentFallbackEngine
from src.schemas import AgentFallbackRequest, AgentFallbackResponse


class AgentFallbackService:
    """Implementation of `mcp.agent.fallback`."""

    def __init__(self, engine: AgentFallbackEngine | None = None) -> None:
        self.engine = engine or AgentFallbackEngine()

    def execute(self, request: AgentFallbackRequest) -> AgentFallbackResponse:
        content = self.engine.generate(
            scene=request.scene,
            user_question=request.user_question,
            context=request.context,
        )
        return AgentFallbackResponse.success(fallback_content=content)


def mcp_agent_fallback(
    request_payload: dict[str, Any] | AgentFallbackRequest,
    service: AgentFallbackService | None = None,
) -> dict[str, Any]:
    try:
        request = (
            request_payload
            if isinstance(request_payload, AgentFallbackRequest)
            else AgentFallbackRequest.model_validate(request_payload)
        )
    except ValidationError as exc:
        response = AgentFallbackResponse.internal_error(
            message="Agent fallback request validation failed.",
            error=exc.json(),
        )
        return response.model_dump(mode="json")

    try:
        svc = service or AgentFallbackService()
        response = svc.execute(request)
    except Exception as exc:  # noqa: BLE001
        response = AgentFallbackResponse.internal_error(
            message="Agent fallback failed.",
            error=str(exc),
        )
    return response.model_dump(mode="json")
