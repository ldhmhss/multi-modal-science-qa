from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from src.config import get_settings
from src.inference import LocalModelClient, ensure_non_empty
from src.schemas import ModelInferenceRequest, ModelInferenceResponse


class ModelInferenceService:
    """Implementation of `mcp.model.inference`."""

    def __init__(self, client: LocalModelClient | None = None) -> None:
        self.settings = get_settings()
        self.client = client or LocalModelClient(
            model_path=self.settings.model_path,
            mode=self.settings.model_inference_mode,
        )

    def execute(self, request: ModelInferenceRequest) -> ModelInferenceResponse:
        prompt = (request.prompt or "").strip()
        if not prompt:
            return ModelInferenceResponse.bad_request(
                message="Parameter validation failed.",
                error="`prompt` is required.",
            )

        model_path = request.model_path or str(self.settings.model_path)
        # reuse current client if model path is same; otherwise create one-off client
        if str(self.client.model_path) == str(model_path):
            client = self.client
        else:
            client = LocalModelClient(model_path=model_path, mode=self.settings.model_inference_mode)

        result = client.generate(
            prompt=prompt,
            max_length=request.max_length or self.settings.max_model_output_tokens,
            temperature=request.temperature if request.temperature is not None else self.settings.model_temperature,
        )
        text = ensure_non_empty(result.text)
        return ModelInferenceResponse.success(
            result=text,
            message=f"Model inference succeeded via {result.backend}.",
        )


def mcp_model_inference(
    request_payload: dict[str, Any] | ModelInferenceRequest,
    service: ModelInferenceService | None = None,
) -> dict[str, Any]:
    try:
        request = (
            request_payload
            if isinstance(request_payload, ModelInferenceRequest)
            else ModelInferenceRequest.model_validate(request_payload)
        )
    except ValidationError as exc:
        response = ModelInferenceResponse.bad_request(
            message="Parameter validation failed.",
            error=exc.json(),
        )
        return response.model_dump(mode="json")

    try:
        svc = service or ModelInferenceService()
        response = svc.execute(request)
    except Exception as exc:  # noqa: BLE001
        response = ModelInferenceResponse.internal_error(
            message="Model inference failed.",
            error=str(exc),
        )
    return response.model_dump(mode="json")
