from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(slots=True)
class TextChunk:
    chunk_id: str
    parent_id: str
    chunk_index: int
    chunk_type: str
    text: str
    token_count: int
    metadata: dict[str, str | int | float | bool]


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    return TOKEN_PATTERN.findall(text)


def chunk_tokens(
    tokens: Iterable[str],
    chunk_size: int = 256,
    overlap: int = 0,
) -> list[list[str]]:
    token_list = list(tokens)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    if not token_list:
        return []

    step = chunk_size - overlap
    chunks: list[list[str]] = []
    for start in range(0, len(token_list), step):
        end = start + chunk_size
        chunk = token_list[start:end]
        if not chunk:
            continue
        chunks.append(chunk)
        if end >= len(token_list):
            break
    return chunks


def chunk_text(text: str, chunk_size: int = 256, overlap: int = 0) -> list[str]:
    token_groups = chunk_tokens(tokenize(text), chunk_size=chunk_size, overlap=overlap)
    return [" ".join(group).strip() for group in token_groups if group]


def make_text_chunks(
    *,
    parent_id: str,
    chunk_type: str,
    text: str,
    base_metadata: dict[str, str | int | float | bool],
    chunk_size: int = 256,
    overlap: int = 0,
) -> list[TextChunk]:
    chunk_texts = chunk_text(text=text, chunk_size=chunk_size, overlap=overlap)
    if not chunk_texts:
        return []

    chunks: list[TextChunk] = []
    for index, chunk_value in enumerate(chunk_texts):
        token_count = len(tokenize(chunk_value))
        chunk_id = f"{parent_id}:{chunk_type}:{index}"
        metadata = dict(base_metadata)
        metadata.update(
            {
                "parent_id": parent_id,
                "chunk_type": chunk_type,
                "chunk_index": index,
                "token_count": token_count,
            }
        )
        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                parent_id=parent_id,
                chunk_index=index,
                chunk_type=chunk_type,
                text=chunk_value,
                token_count=token_count,
                metadata=metadata,
            )
        )
    return chunks
