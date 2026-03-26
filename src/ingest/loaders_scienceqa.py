from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from src.config import get_settings
from src.schemas import DatasetName, NormalizedQARecord

SCIENCEQA_TASK_CLOSED_CHOICE = "closed choice"
SCIENCEQA_TASK_TRUE_FALSE = "true-or false"
SCIENCEQA_TASK_YES_NO = "yes or no"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _build_split_map(pid_splits: dict[str, Any]) -> dict[str, str]:
    split_map: dict[str, str] = {}
    for split_name, pid_list in pid_splits.items():
        if not isinstance(pid_list, list):
            continue
        for pid in pid_list:
            split_map[str(pid)] = split_name
    return split_map


def _normalize_choices(raw_choices: Any) -> list[str]:
    if raw_choices is None:
        return []
    if not isinstance(raw_choices, list):
        return [str(raw_choices)]
    return [str(choice) for choice in raw_choices]


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resolve_answer_text(choices: list[str], answer_index: int | None) -> str:
    if answer_index is None:
        return ""
    if answer_index < 0 or answer_index >= len(choices):
        return ""
    return choices[answer_index]


def _dataset_name_by_task(task: str) -> DatasetName:
    normalized_task = task.strip().lower()
    if normalized_task == SCIENCEQA_TASK_TRUE_FALSE:
        return "dataset3"
    if normalized_task == SCIENCEQA_TASK_YES_NO:
        return "dataset4"
    return "dataset1"


def normalize_scienceqa_record(
    pid: str,
    raw: dict[str, Any],
    split_map: dict[str, str] | None = None,
) -> NormalizedQARecord:
    split_map = split_map or {}

    task = str(raw.get("task", SCIENCEQA_TASK_CLOSED_CHOICE))
    choices = _normalize_choices(raw.get("choices"))
    answer_index = _safe_int(raw.get("answer"))
    answer_text = _resolve_answer_text(choices, answer_index)
    split = str(raw.get("split") or split_map.get(str(pid), ""))

    dataset_name = _dataset_name_by_task(task)

    return NormalizedQARecord(
        record_id=f"{dataset_name}-{pid}",
        source_dataset=dataset_name,
        source_split=split,
        task=task,
        question=str(raw.get("question", "")),
        choices=choices,
        answer_index=answer_index,
        answer_text=answer_text,
        context="",
        hint=str(raw.get("hint", "")),
        image=str(raw.get("image", "")),
        lecture=str(raw.get("lecture", "")),
        solution=str(raw.get("solution", "")),
        grade=str(raw.get("grade", "")),
        subject=str(raw.get("subject", "")),
        topic=str(raw.get("topic", "")),
        category=str(raw.get("category", "")),
        skill=str(raw.get("skill", "")),
        raw_id=str(pid),
        metadata={
            "pid": str(pid),
            "chunk_parent": str(pid),
            "source": "scienceqa",
        },
    )


def load_scienceqa_records(
    problems_path: Path | None = None,
    pid_splits_path: Path | None = None,
    include_tasks: Iterable[str] | None = None,
) -> list[NormalizedQARecord]:
    settings = get_settings()
    resolved_problems_path = problems_path or settings.scienceqa_problems_path
    resolved_splits_path = pid_splits_path or settings.scienceqa_pid_splits_path

    raw_problems = _load_json(resolved_problems_path)
    raw_pid_splits = _load_json(resolved_splits_path) if resolved_splits_path.exists() else {}
    split_map = _build_split_map(raw_pid_splits)

    task_filter = {task.strip().lower() for task in include_tasks} if include_tasks else None

    normalized_records: list[NormalizedQARecord] = []
    for pid, raw_record in raw_problems.items():
        if not isinstance(raw_record, dict):
            continue
        task_value = str(raw_record.get("task", SCIENCEQA_TASK_CLOSED_CHOICE)).strip().lower()
        if task_filter and task_value not in task_filter:
            continue
        normalized_records.append(normalize_scienceqa_record(str(pid), raw_record, split_map))

    return normalized_records


def load_dataset1_records(
    problems_path: Path | None = None,
    pid_splits_path: Path | None = None,
) -> list[NormalizedQARecord]:
    return load_scienceqa_records(
        problems_path=problems_path,
        pid_splits_path=pid_splits_path,
        include_tasks=[SCIENCEQA_TASK_CLOSED_CHOICE],
    )


def load_dataset3_records(
    problems_path: Path | None = None,
    pid_splits_path: Path | None = None,
) -> list[NormalizedQARecord]:
    return load_scienceqa_records(
        problems_path=problems_path,
        pid_splits_path=pid_splits_path,
        include_tasks=[SCIENCEQA_TASK_TRUE_FALSE],
    )


def load_dataset4_records(
    problems_path: Path | None = None,
    pid_splits_path: Path | None = None,
) -> list[NormalizedQARecord]:
    return load_scienceqa_records(
        problems_path=problems_path,
        pid_splits_path=pid_splits_path,
        include_tasks=[SCIENCEQA_TASK_YES_NO],
    )
