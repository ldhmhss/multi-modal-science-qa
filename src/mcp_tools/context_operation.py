from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from src.context import ContextCleaner, ContextStore, SemanticMemory
from src.schemas import ContextOperationRequest, ContextOperationResponse, ContextTurnRecord


class ContextOperationService:
    """Implementation of `mcp.context.operation`."""

    def __init__(
        self,
        store: ContextStore | None = None,
        semantic_memory: SemanticMemory | None = None,
        cleaner: ContextCleaner | None = None,
    ) -> None:
        self.store = store or ContextStore()
        self.semantic_memory = semantic_memory or SemanticMemory(store=self.store)
        self.cleaner = cleaner or ContextCleaner(store=self.store)

    @staticmethod
    def _to_record(session_id: str, payload: ContextTurnRecord | dict[str, Any]) -> ContextTurnRecord:
        if isinstance(payload, ContextTurnRecord):
            if not payload.session_id:
                payload.session_id = session_id
            return payload
        data = dict(payload)
        data.setdefault("session_id", session_id)
        return ContextTurnRecord.model_validate(data)

    def execute(self, request: ContextOperationRequest) -> ContextOperationResponse:
        op = request.operation_type
        if op == "save":
            return self._save(request)
        if op == "update":
            return self._update(request)
        if op == "get":
            return self._get(request)
        if op == "clean":
            return self._clean(request)
        return ContextOperationResponse.bad_request("Invalid operation_type.")

    def _save(self, request: ContextOperationRequest) -> ContextOperationResponse:
        if request.context_data is None:
            return ContextOperationResponse.bad_request(
                message="Parameter validation failed.",
                error="`context_data` is required for save.",
            )
        record = self._to_record(request.session_id, request.context_data)
        result = self.store.save_turn(record)
        return ContextOperationResponse.success(message="Context save succeeded.", data=result)

    def _update(self, request: ContextOperationRequest) -> ContextOperationResponse:
        if request.context_data is None:
            return ContextOperationResponse.bad_request(
                message="Parameter validation failed.",
                error="`context_data` is required for update.",
            )
        record = self._to_record(request.session_id, request.context_data)
        result = self.store.update_turn(record)
        return ContextOperationResponse.success(message="Context update succeeded.", data=result)

    def _get(self, request: ContextOperationRequest) -> ContextOperationResponse:
        if request.round_num is not None:
            record = self.store.get_turn(request.session_id, request.round_num)
            payload = record.model_dump(mode="json") if record else None
            return ContextOperationResponse.success(
                message="Context get succeeded.",
                data={"mode": "precise", "record": payload},
            )

        if request.query_text:
            records = self.semantic_memory.search(
                session_id=request.session_id,
                query_text=request.query_text,
                top_k=request.top_k,
                threshold=request.threshold,
            )
            return ContextOperationResponse.success(
                message="Context semantic get succeeded.",
                data={"mode": "semantic", "records": records},
            )

        records = [row.model_dump(mode="json") for row in self.store.get_session_turns(request.session_id)]
        return ContextOperationResponse.success(
            message="Context get succeeded.",
            data={"mode": "session", "records": records},
        )

    def _clean(self, request: ContextOperationRequest) -> ContextOperationResponse:
        if request.round_num is not None:
            deleted = self.cleaner.clean_round(request.session_id, request.round_num)
            return ContextOperationResponse.success(
                message="Context clean succeeded.",
                data={"mode": "round", "deleted": deleted},
            )

        if request.session_id == "*":
            summary = self.cleaner.clean_expired(expire_seconds=request.expire_time)
            return ContextOperationResponse.success(
                message="Context clean succeeded.",
                data={"mode": "expired", **summary},
            )

        deleted = self.cleaner.clean_session(request.session_id)
        return ContextOperationResponse.success(
            message="Context clean succeeded.",
            data={"mode": "session", "deleted": deleted},
        )


def mcp_context_operation(
    request_payload: dict[str, Any] | ContextOperationRequest,
    service: ContextOperationService | None = None,
) -> dict[str, Any]:
    try:
        request = (
            request_payload
            if isinstance(request_payload, ContextOperationRequest)
            else ContextOperationRequest.model_validate(request_payload)
        )
    except ValidationError as exc:
        response = ContextOperationResponse.bad_request(
            message="Parameter validation failed.",
            error=exc.json(),
        )
        return response.model_dump(mode="json")

    try:
        svc = service or ContextOperationService()
        response = svc.execute(request)
    except Exception as exc:  # noqa: BLE001
        response = ContextOperationResponse.internal_error(
            message="Context operation failed.",
            error=str(exc),
        )
    return response.model_dump(mode="json")
