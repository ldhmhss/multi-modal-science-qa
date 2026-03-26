from __future__ import annotations

from src.ingest.index_builder import (
    CHUNK_TYPE_EXPLANATION,
    CHUNK_TYPE_QUESTION,
    build_chunks_for_record,
)
from src.schemas import NormalizedQARecord


def test_dataset1_generates_dual_chunk_types() -> None:
    record = NormalizedQARecord(
        record_id="dataset1-1",
        source_dataset="dataset1",
        source_split="train",
        task="closed choice",
        question="Which one is north?",
        choices=["A", "B", "C"],
        answer_index=0,
        answer_text="A",
        lecture="north is up",
        solution="so choose A",
        raw_id="1",
    )
    chunks = build_chunks_for_record(record, chunk_size=16)
    types = {chunk.chunk_type for chunk in chunks}
    assert CHUNK_TYPE_QUESTION in types
    assert CHUNK_TYPE_EXPLANATION in types
