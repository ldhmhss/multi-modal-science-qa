from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

OperationType = Literal["search", "insert", "update", "delete"]


class ChromaDataItem(BaseModel):
    """Generic item payload for insert/update/delete operations."""

    chunk_id: str | None = None
    text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChromaOperationRequest(BaseModel):
    operation_type: OperationType
    query: str | None = None
    metadata_filter: dict[str, Any] | None = None
    data: list[ChromaDataItem] | None = None
    top_k: int = 5
    threshold: float = 0.5


class ChromaSearchHit(BaseModel):
    chunk_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float
    distance: float


class ChromaOperationResponse(BaseModel):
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
    ) -> "ChromaOperationResponse":
        return cls(code=200, message=message, data=data)

    @classmethod
    def bad_request(cls, message: str, error: str | None = None) -> "ChromaOperationResponse":
        return cls(code=400, message=message, error=error)

    @classmethod
    def internal_error(cls, message: str, error: str | None = None) -> "ChromaOperationResponse":
        return cls(code=500, message=message, error=error)
