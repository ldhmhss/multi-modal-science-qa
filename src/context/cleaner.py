from __future__ import annotations

from src.context.store import ContextStore


class ContextCleaner:
    def __init__(self, store: ContextStore | None = None) -> None:
        self.store = store or ContextStore()

    def clean_expired(self, expire_seconds: int) -> dict[str, int]:
        return self.store.clean_expired(expire_seconds=expire_seconds)

    def clean_session(self, session_id: str) -> int:
        return self.store.clean_session(session_id=session_id)

    def clean_round(self, session_id: str, round_num: int) -> int:
        return self.store.clean_round(session_id=session_id, round_num=round_num)
