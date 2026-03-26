from __future__ import annotations

from src.context import ContextStore
from src.schemas import ContextTurnRecord


class RewriteContextFetcher:
    def __init__(self, store: ContextStore | None = None) -> None:
        self.store = store or ContextStore()

    def get_history(self, session_id: str) -> list[ContextTurnRecord]:
        return self.store.get_session_turns(session_id=session_id)

    @staticmethod
    def get_last_turn(history: list[ContextTurnRecord]) -> ContextTurnRecord | None:
        if not history:
            return None
        return history[-1]

    @staticmethod
    def get_previous_turn(history: list[ContextTurnRecord], offset: int = 1) -> ContextTurnRecord | None:
        if not history:
            return None
        index = len(history) - 1 - offset
        if index < 0:
            return None
        return history[index]
