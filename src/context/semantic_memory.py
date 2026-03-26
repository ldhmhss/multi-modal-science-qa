from __future__ import annotations

from typing import Any

from src.context.store import ContextStore


class SemanticMemory:
    def __init__(self, store: ContextStore | None = None) -> None:
        self.store = store or ContextStore()

    def search(
        self,
        session_id: str,
        query_text: str,
        top_k: int = 5,
        threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        return self.store.semantic_get(
            session_id=session_id,
            query_text=query_text,
            top_k=top_k,
            threshold=threshold,
        )
