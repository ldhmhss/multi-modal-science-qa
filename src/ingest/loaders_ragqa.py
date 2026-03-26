from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.schemas import NormalizedQARecord

RAGQA_DEFAULT_FILES = ("train.csv", "val.csv", "test.csv")
RAGQA_TASK_NAME = "问答类"


def _open_tabular_reader(file_path: Path) -> csv.DictReader:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = "\t"

    file_obj = file_path.open("r", encoding="utf-8", newline="")
    reader = csv.DictReader(file_obj, delimiter=delimiter)
    setattr(reader, "_file_obj", file_obj)
    return reader


def _extract_field(row: dict[str, Any], primary: str, fallback: str = "") -> str:
    value = row.get(primary)
    if value is None and fallback:
        value = row.get(fallback)
    return str(value or "").strip()


def _normalize_ragqa_row(row: dict[str, Any], split_name: str, row_index: int) -> NormalizedQARecord:
    question = _extract_field(row, "Question", "question")
    answer = _extract_field(row, "Answer", "answer")
    context = _extract_field(row, "Context", "context")

    return NormalizedQARecord(
        record_id=f"dataset2-{split_name}-{row_index}",
        source_dataset="dataset2",
        source_split=split_name,
        task=RAGQA_TASK_NAME,
        question=question,
        choices=[],
        answer_index=None,
        answer_text=answer,
        context=context,
        raw_id=str(row_index),
        metadata={
            "row_index": row_index,
            "source": "rag_scientific_qa",
        },
    )


def load_ragqa_records(
    data_dir: Path | None = None,
    files: tuple[str, ...] = RAGQA_DEFAULT_FILES,
) -> list[NormalizedQARecord]:
    settings = get_settings()
    resolved_data_dir = data_dir or settings.ragqa_data_dir

    normalized_records: list[NormalizedQARecord] = []
    global_row_idx = 1

    for file_name in files:
        file_path = resolved_data_dir / file_name
        if not file_path.exists():
            continue

        split_name = file_path.stem.lower()
        reader = _open_tabular_reader(file_path)
        try:
            for row in reader:
                normalized_records.append(_normalize_ragqa_row(row, split_name, global_row_idx))
                global_row_idx += 1
        finally:
            file_obj = getattr(reader, "_file_obj", None)
            if file_obj is not None:
                file_obj.close()

    return normalized_records
