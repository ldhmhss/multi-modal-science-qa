from __future__ import annotations

from src.ingest.chunker import chunk_text, chunk_tokens, make_text_chunks, tokenize


def test_chunk_tokens_respects_chunk_size() -> None:
    tokens = [f"t{i}" for i in range(600)]
    chunks = chunk_tokens(tokens, chunk_size=256, overlap=0)
    assert len(chunks) == 3
    assert len(chunks[0]) == 256
    assert len(chunks[1]) == 256
    assert len(chunks[2]) == 88


def test_chunk_text_on_empty_input() -> None:
    assert chunk_text("", chunk_size=256) == []
    assert tokenize("") == []


def test_make_text_chunks_adds_metadata() -> None:
    text = "hello world " * 300
    chunks = make_text_chunks(
        parent_id="p1",
        chunk_type="题干索引",
        text=text,
        base_metadata={"source_dataset": "dataset1"},
        chunk_size=256,
    )
    assert len(chunks) >= 2
    assert chunks[0].metadata["source_dataset"] == "dataset1"
    assert chunks[0].metadata["chunk_type"] == "题干索引"
