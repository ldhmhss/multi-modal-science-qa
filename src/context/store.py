from __future__ import annotations

import json
import time
from typing import Any

from src.config import get_settings
from src.retrieval import ChromaVectorClient
from src.schemas import ContextTurnRecord


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class ContextStore:
    """Session-level context storage backed by a dedicated Chroma collection."""

    def __init__(self, client: ChromaVectorClient | None = None) -> None:
        settings = get_settings()
        self.settings = settings
        self.client = client or ChromaVectorClient(collection_name=settings.chroma_collection_context)

    @staticmethod
    def _record_id(session_id: str, round_num: int) -> str:
        return f"ctx:{session_id}:{round_num}"

    @staticmethod
    def context_id(session_id: str, round_num: int) -> str:
        return ContextStore._record_id(session_id, round_num)

    @staticmethod
    def _vector_text(record: ContextTurnRecord) -> str:
        meta = record.metadata or {}
        parent_ids = meta.get("retrieval_parent_ids", [])
        parent_str = ",".join(str(item) for item in parent_ids) if isinstance(parent_ids, list) else str(parent_ids or "")
        related_rounds = ",".join(str(item) for item in (record.related_round_nums or []))
        dataset_tags = ",".join(str(item) for item in (record.shared_dataset_tags or []))
        labels = json.dumps(record.data_labels or {}, ensure_ascii=False)
        return "\n".join(
            [
                f"context_id: {record.context_id or ContextStore._record_id(record.session_id, record.round_num)}",
                f"round_num: {record.round_num}",
                f"user_question: {record.user_question}",
                f"question: {record.question}",
                f"rewritten_question: {record.rewritten_question}",
                f"question_type: {record.question_type}",
                f"intent: {record.need_type}",
                f"solution: {record.solution}",
                f"answer: {record.answer}",
                f"top_parent_id: {meta.get('retrieval_top_parent_id', '')}",
                f"top_raw_id: {meta.get('retrieval_top_raw_id', '')}",
                f"retrieval_parent_ids: {parent_str}",
                f"related_round_nums: {related_rounds}",
                f"shared_dataset_tags: {dataset_tags}",
                f"data_labels: {labels}",
            ]
        ).strip()

    @staticmethod
    def _metadata(record: ContextTurnRecord) -> dict[str, str | int | float | bool]:
        payload = record.model_dump(mode="json")
        extra_meta = record.metadata or {}
        top_parent_id = str(extra_meta.get("retrieval_top_parent_id", "")).strip()
        top_raw_id = str(extra_meta.get("retrieval_top_raw_id", "")).strip()
        context_id = record.context_id or ContextStore._record_id(record.session_id, record.round_num)
        related_rounds = ",".join(str(item) for item in (record.related_round_nums or []))
        dataset_tags = ",".join(str(item) for item in (record.shared_dataset_tags or []))
        return {
            "session_id": record.session_id,
            "round_num": int(record.round_num),
            "timestamp_ms": int(record.timestamp_ms),
            "need_type": record.need_type or "",
            "question_type": record.question_type or "",
            "context_id": context_id,
            "related_rounds": related_rounds,
            "dataset_tags": dataset_tags,
            "top_parent_id": top_parent_id,
            "top_raw_id": top_raw_id,
            "record_json": json.dumps(payload, ensure_ascii=False),
        }

    @staticmethod
    def _parse_record(item: dict[str, Any]) -> ContextTurnRecord:
        metadata = item.get("metadata") or {}
        record_json = metadata.get("record_json")
        if isinstance(record_json, str) and record_json.strip():
            raw = json.loads(record_json)
            return ContextTurnRecord.model_validate(raw)
        # fallback if old data has no record_json
        return ContextTurnRecord(
            session_id=str(metadata.get("session_id", "")),
            round_num=_to_int(metadata.get("round_num"), 0),
            timestamp_ms=_to_int(metadata.get("timestamp_ms"), 0),
            user_question="",
            system_response="",
        )

    def _get_session_items(self, session_id: str) -> list[dict[str, Any]]:
        return self.client.get(metadata_filter={"session_id": session_id})

    def get_session_turns(self, session_id: str) -> list[ContextTurnRecord]:
        items = self._get_session_items(session_id)
        records = [self._parse_record(item) for item in items]
        return sorted(records, key=lambda row: row.round_num)

    def get_turn(self, session_id: str, round_num: int) -> ContextTurnRecord | None:
        items = self.client.get(
            metadata_filter={"session_id": session_id, "round_num": int(round_num)},
            limit=1,
        )
        if not items:
            return None
        return self._parse_record(items[0])

    def semantic_get(
        self,
        session_id: str,
        query_text: str,
        top_k: int = 5,
        threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        hits = self.client.query(
            query_text=query_text,
            top_k=top_k,
            threshold=threshold,
            metadata_filter={"session_id": session_id},
        )
        output: list[dict[str, Any]] = []
        for hit in hits:
            metadata = hit.metadata or {}
            record_json = metadata.get("record_json")
            raw = json.loads(record_json) if isinstance(record_json, str) and record_json else {}
            output.append(
                {
                    "score": hit.score,
                    "distance": hit.distance,
                    "record": raw,
                }
            )
        return output

    def _trim_if_needed(self, session_id: str) -> int:
        records = self.get_session_turns(session_id)
        if len(records) < self.settings.context_max_rounds:
            return 0
        keep = max(1, self.settings.context_keep_recent_rounds)
        to_remove = max(0, len(records) - keep + 1)
        old_records = records[:to_remove]
        ids = [self._record_id(session_id, record.round_num) for record in old_records]
        if ids:
            self.client.delete(ids=ids)
        return len(ids)

    def save_turn(self, record: ContextTurnRecord) -> dict[str, Any]:
        trimmed = self._trim_if_needed(record.session_id)
        chunk_id = self._record_id(record.session_id, record.round_num)
        self.client.upsert(
            ids=[chunk_id],
            texts=[self._vector_text(record)],
            metadatas=[self._metadata(record)],
        )
        return {"saved": 1, "trimmed": trimmed, "id": chunk_id}

    def update_turn(self, record: ContextTurnRecord) -> dict[str, Any]:
        chunk_id = self._record_id(record.session_id, record.round_num)
        self.client.upsert(
            ids=[chunk_id],
            texts=[self._vector_text(record)],
            metadatas=[self._metadata(record)],
        )
        return {"updated": 1, "id": chunk_id}

    def clean_round(self, session_id: str, round_num: int) -> int:
        chunk_id = self._record_id(session_id, round_num)
        self.client.delete(ids=[chunk_id])
        return 1

    def clean_session(self, session_id: str) -> int:
        items = self._get_session_items(session_id)
        ids = [item.get("chunk_id", "") for item in items if item.get("chunk_id")]
        if ids:
            self.client.delete(ids=ids)
        return len(ids)

    def reset_all(self) -> None:
        self.client.reset_collection()

    def clean_expired(self, expire_seconds: int, now_ms: int | None = None) -> dict[str, int]:
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        cutoff = now - max(0, expire_seconds) * 1000

        items = self.client.get()
        grouped: dict[str, list[tuple[str, int]]] = {}
        for item in items:
            metadata = item.get("metadata") or {}
            sid = str(metadata.get("session_id", ""))
            rid = str(item.get("chunk_id", ""))
            ts = _to_int(metadata.get("timestamp_ms"), 0)
            grouped.setdefault(sid, []).append((rid, ts))

        deleted_sessions = 0
        deleted_records = 0
        for sid, values in grouped.items():
            if not sid:
                continue
            last_ts = max(ts for _, ts in values) if values else 0
            if last_ts and last_ts < cutoff:
                ids = [rid for rid, _ in values if rid]
                if ids:
                    self.client.delete(ids=ids)
                    deleted_sessions += 1
                    deleted_records += len(ids)
        return {"sessions": deleted_sessions, "records": deleted_records}
