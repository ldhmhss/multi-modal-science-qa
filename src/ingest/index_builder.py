from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Iterable

from src.ingest.chunker import TextChunk, make_text_chunks
from src.ingest.loaders_ragqa import load_ragqa_records
from src.ingest.loaders_scienceqa import (
    load_dataset1_records,
    load_dataset3_records,
    load_dataset4_records,
)
from src.retrieval import ChromaVectorClient
from src.schemas import NormalizedQARecord

CHUNK_TYPE_QUESTION = "题干索引"
CHUNK_TYPE_EXPLANATION = "解析知识点索引"
CHUNK_TYPE_QA = "问答索引"
CHUNK_TYPE_BINARY = "判断索引"


def _choices_to_text(choices: list[str]) -> str:
    if not choices:
        return ""
    lines = [f"{idx}. {value}" for idx, value in enumerate(choices)]
    return "\n".join(lines)


def _compact_text(parts: Iterable[str]) -> str:
    return "\n".join(part.strip() for part in parts if part and part.strip())


def _base_metadata(record: NormalizedQARecord) -> dict[str, str | int | float | bool]:
    return {
        "record_id": record.record_id,
        "raw_id": record.raw_id,
        "source_dataset": record.source_dataset,
        "source_split": record.source_split or "",
        "task": record.task or "",
        "grade": record.grade or "",
        "subject": record.subject or "",
        "topic": record.topic or "",
        "category": record.category or "",
        "skill": record.skill or "",
    }


def _normalize_metadata(metadata: dict[str, object]) -> dict[str, str | int | float | bool]:
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            normalized[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        else:
            normalized[key] = json.dumps(value, ensure_ascii=False)
    return normalized


def _chunk_dataset1_record(record: NormalizedQARecord, chunk_size: int) -> list[TextChunk]:
    parent_id = f"scienceqa:{record.raw_id}"
    metadata = _base_metadata(record)
    metadata["index_family"] = "scienceqa_parent"

    question_text = _compact_text(
        [
            f"question: {record.question}",
            f"choices:\n{_choices_to_text(record.choices)}",
            f"answer_index: {record.answer_index if record.answer_index is not None else ''}",
            f"answer_text: {record.answer_text}",
        ]
    )
    explanation_text = _compact_text(
        [
            f"answer_text: {record.answer_text}",
            f"lecture: {record.lecture}",
            f"solution: {record.solution}",
        ]
    )

    chunks: list[TextChunk] = []
    chunks.extend(
        make_text_chunks(
            parent_id=parent_id,
            chunk_type=CHUNK_TYPE_QUESTION,
            text=question_text,
            base_metadata=_normalize_metadata(metadata),
            chunk_size=chunk_size,
        )
    )
    chunks.extend(
        make_text_chunks(
            parent_id=parent_id,
            chunk_type=CHUNK_TYPE_EXPLANATION,
            text=explanation_text,
            base_metadata=_normalize_metadata(metadata),
            chunk_size=chunk_size,
        )
    )
    return chunks


def _chunk_dataset2_record(record: NormalizedQARecord, chunk_size: int) -> list[TextChunk]:
    parent_id = f"ragqa:{record.raw_id}"
    metadata = _base_metadata(record)
    metadata["index_family"] = "ragqa_parent"
    qa_text = _compact_text(
        [
            f"question: {record.question}",
            f"answer: {record.answer_text}",
            f"context: {record.context}",
        ]
    )
    return make_text_chunks(
        parent_id=parent_id,
        chunk_type=CHUNK_TYPE_QA,
        text=qa_text,
        base_metadata=_normalize_metadata(metadata),
        chunk_size=chunk_size,
    )


def _chunk_dataset34_record(record: NormalizedQARecord, chunk_size: int) -> list[TextChunk]:
    parent_id = f"scienceqa_binary:{record.raw_id}"
    metadata = _base_metadata(record)
    metadata["index_family"] = "scienceqa_binary_parent"
    binary_text = _compact_text(
        [
            f"question: {record.question}",
            f"choices:\n{_choices_to_text(record.choices)}",
            f"answer_index: {record.answer_index if record.answer_index is not None else ''}",
            f"answer_text: {record.answer_text}",
        ]
    )
    return make_text_chunks(
        parent_id=parent_id,
        chunk_type=CHUNK_TYPE_BINARY,
        text=binary_text,
        base_metadata=_normalize_metadata(metadata),
        chunk_size=chunk_size,
    )


def build_chunks_for_record(record: NormalizedQARecord, chunk_size: int = 256) -> list[TextChunk]:
    if record.source_dataset == "dataset1":
        return _chunk_dataset1_record(record, chunk_size=chunk_size)
    if record.source_dataset == "dataset2":
        return _chunk_dataset2_record(record, chunk_size=chunk_size)
    if record.source_dataset in {"dataset3", "dataset4"}:
        return _chunk_dataset34_record(record, chunk_size=chunk_size)
    return []


def _truncate(records: list[NormalizedQARecord], limit: int | None) -> list[NormalizedQARecord]:
    if limit is None or limit <= 0:
        return records
    return records[:limit]


def load_all_normalized_records(
    *,
    max_records_per_dataset: int | None = None,
) -> dict[str, list[NormalizedQARecord]]:
    dataset1 = _truncate(load_dataset1_records(), max_records_per_dataset)
    dataset2 = _truncate(load_ragqa_records(), max_records_per_dataset)
    dataset3 = _truncate(load_dataset3_records(), max_records_per_dataset)
    dataset4 = _truncate(load_dataset4_records(), max_records_per_dataset)
    return {
        "dataset1": dataset1,
        "dataset2": dataset2,
        "dataset3": dataset3,
        "dataset4": dataset4,
    }


def summarize_counts(grouped_records: dict[str, list[NormalizedQARecord]]) -> dict[str, int]:
    return {name: len(records) for name, records in grouped_records.items()}


def build_index(
    *,
    chunk_size: int = 256,
    batch_size: int = 256,
    recreate_collection: bool = False,
    dry_run: bool = False,
    max_records_per_dataset: int | None = None,
) -> dict[str, object]:
    grouped = load_all_normalized_records(max_records_per_dataset=max_records_per_dataset)
    counts = summarize_counts(grouped)
    task_counter: Counter[str] = Counter()
    chunk_type_counter: Counter[str] = Counter()
    chunk_count_by_dataset: Counter[str] = Counter()

    vector_client = None if dry_run else ChromaVectorClient()
    if vector_client is not None and recreate_collection:
        vector_client.reset_collection()

    batch_ids: list[str] = []
    batch_docs: list[str] = []
    batch_metas: list[dict[str, str | int | float | bool]] = []

    def flush() -> None:
        if vector_client is None or not batch_ids:
            return
        vector_client.upsert(ids=batch_ids, texts=batch_docs, metadatas=batch_metas)
        batch_ids.clear()
        batch_docs.clear()
        batch_metas.clear()

    for dataset_name, records in grouped.items():
        for record in records:
            task_counter[record.task] += 1
            chunks = build_chunks_for_record(record, chunk_size=chunk_size)
            for chunk in chunks:
                chunk_type_counter[chunk.chunk_type] += 1
                chunk_count_by_dataset[dataset_name] += 1
                if dry_run:
                    continue
                batch_ids.append(chunk.chunk_id)
                batch_docs.append(chunk.text)
                batch_metas.append(chunk.metadata)
                if len(batch_ids) >= batch_size:
                    flush()
    flush()

    return {
        "records": counts,
        "tasks": dict(task_counter),
        "chunks": dict(chunk_type_counter),
        "chunks_by_dataset": dict(chunk_count_by_dataset),
        "dry_run": dry_run,
        "chunk_size": chunk_size,
        "batch_size": batch_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build chunked index for Science QA datasets.")
    parser.add_argument("--chunk-size", type=int, default=256, help="Token length of each child chunk.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for Chroma upsert.")
    parser.add_argument("--dry-run", action="store_true", help="Build chunks without writing to Chroma.")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection before indexing.")
    parser.add_argument(
        "--max-records-per-dataset",
        type=int,
        default=None,
        help="Optional cap for quick validation runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_index(
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        recreate_collection=args.recreate,
        dry_run=args.dry_run,
        max_records_per_dataset=args.max_records_per_dataset,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
