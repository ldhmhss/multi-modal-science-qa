from __future__ import annotations

import json
from uuid import uuid4

from pydantic import ValidationError

from src.config import get_settings
from src.retrieval import ChromaVectorClient
from src.schemas import ChromaOperationRequest, ChromaOperationResponse, ChromaSearchHit


def _normalize_metadata(metadata: dict[str, object] | None) -> dict[str, str | int | float | bool]:
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            normalized[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        else:
            normalized[key] = json.dumps(value, ensure_ascii=False)
    return normalized


class ChromaOperationService:
    """Implementation of `mcp.chroma.operation` for search/insert/update/delete."""

    def __init__(self, client: ChromaVectorClient | None = None) -> None:
        self._client = client or ChromaVectorClient()
        self._settings = get_settings()

    def execute(self, request: ChromaOperationRequest) -> ChromaOperationResponse:
        operation = request.operation_type
        if operation == "search":
            return self._search(request)
        if operation == "insert":
            return self._upsert(request, operation_name="insert")
        if operation == "update":
            return self._upsert(request, operation_name="update")
        if operation == "delete":
            return self._delete(request)
        return ChromaOperationResponse.bad_request(message="Invalid operation_type.")

    def _search(self, request: ChromaOperationRequest) -> ChromaOperationResponse:
        if not request.query or not request.query.strip():
            return ChromaOperationResponse.bad_request(
                message="Parameter validation failed.",
                error="`query` is required for search.",
            )

        top_k = request.top_k or self._settings.retrieval_top_k
        threshold = request.threshold if request.threshold is not None else self._settings.retrieval_threshold

        hits = self._client.query(
            query_text=request.query,
            top_k=top_k,
            metadata_filter=request.metadata_filter,
            threshold=threshold,
        )
        payload = [
            ChromaSearchHit(
                chunk_id=hit.chunk_id,
                text=hit.text,
                metadata=hit.metadata,
                score=hit.score,
                distance=hit.distance,
            ).model_dump(mode="json")
            for hit in hits
        ]
        return ChromaOperationResponse.success(
            message="Chroma search succeeded.",
            data=payload,
        )

    def _upsert(self, request: ChromaOperationRequest, operation_name: str) -> ChromaOperationResponse:
        if not request.data:
            return ChromaOperationResponse.bad_request(
                message="Parameter validation failed.",
                error="`data` is required for insert/update.",
            )

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []

        for index, item in enumerate(request.data):
            text = (item.text or "").strip()
            if not text:
                return ChromaOperationResponse.bad_request(
                    message="Parameter validation failed.",
                    error=f"`data[{index}].text` must be non-empty for {operation_name}.",
                )

            chunk_id = (item.chunk_id or "").strip() or f"mcp-{uuid4().hex}"
            metadata = _normalize_metadata(item.metadata)
            if "chunk_id" not in metadata:
                metadata["chunk_id"] = chunk_id

            ids.append(chunk_id)
            texts.append(text)
            metadatas.append(metadata)

        self._client.upsert(ids=ids, texts=texts, metadatas=metadatas)
        return ChromaOperationResponse.success(
            message=f"Chroma {operation_name} succeeded.",
            data={"count": len(ids), "ids": ids},
        )

    def _delete(self, request: ChromaOperationRequest) -> ChromaOperationResponse:
        ids: list[str] = []
        if request.data:
            for item in request.data:
                chunk_id = (item.chunk_id or "").strip()
                if chunk_id:
                    ids.append(chunk_id)

        metadata_filter = request.metadata_filter
        if not ids and not metadata_filter:
            return ChromaOperationResponse.bad_request(
                message="Parameter validation failed.",
                error="`data.chunk_id` or `metadata_filter` is required for delete.",
            )

        self._client.delete(ids=ids or None, metadata_filter=metadata_filter)
        return ChromaOperationResponse.success(
            message="Chroma delete succeeded.",
            data={"count": len(ids), "ids": ids, "metadata_filter": metadata_filter or {}},
        )


def mcp_chroma_operation(
    request_payload: dict[str, object] | ChromaOperationRequest,
    client: ChromaVectorClient | None = None,
) -> dict[str, object]:
    """Public function compatible with MCP tool style invocation."""

    try:
        request = (
            request_payload
            if isinstance(request_payload, ChromaOperationRequest)
            else ChromaOperationRequest.model_validate(request_payload)
        )
    except ValidationError as exc:
        response = ChromaOperationResponse.bad_request(
            message="Parameter validation failed.",
            error=exc.json(),
        )
        return response.model_dump(mode="json")

    try:
        service = ChromaOperationService(client=client)
        response = service.execute(request)
    except Exception as exc:  # noqa: BLE001
        response = ChromaOperationResponse.internal_error(
            message="Chroma operation failed.",
            error=str(exc),
        )
    return response.model_dump(mode="json")
