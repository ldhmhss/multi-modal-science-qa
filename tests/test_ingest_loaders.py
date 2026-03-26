from __future__ import annotations

import json
from pathlib import Path

from src.ingest.loaders_ragqa import RAGQA_TASK_NAME, load_ragqa_records
from src.ingest.loaders_scienceqa import (
    SCIENCEQA_TASK_CLOSED_CHOICE,
    SCIENCEQA_TASK_TRUE_FALSE,
    SCIENCEQA_TASK_YES_NO,
    load_dataset1_records,
    load_dataset3_records,
    load_dataset4_records,
    load_scienceqa_records,
)


def test_scienceqa_loader_normalizes_and_partitions(tmp_path: Path) -> None:
    problems = {
        "1": {
            "question": "Which is north?",
            "choices": ["A", "B", "C"],
            "answer": 0,
            "task": SCIENCEQA_TASK_CLOSED_CHOICE,
            "grade": "二年级",
            "subject": "社会科学",
            "topic": "地理",
            "split": "train",
        },
        "2": {
            "question": "Is this true?",
            "choices": ["true", "false"],
            "answer": 1,
            "task": SCIENCEQA_TASK_TRUE_FALSE,
        },
        "3": {
            "question": "Is this yes/no?",
            "choices": ["no", "yes"],
            "answer": 1,
            "task": SCIENCEQA_TASK_YES_NO,
        },
    }
    pid_splits = {"train": ["1"], "val": ["2", "3"]}

    problems_path = tmp_path / "problems.json"
    splits_path = tmp_path / "pid_splits.json"
    problems_path.write_text(json.dumps(problems, ensure_ascii=False), encoding="utf-8")
    splits_path.write_text(json.dumps(pid_splits, ensure_ascii=False), encoding="utf-8")

    all_records = load_scienceqa_records(problems_path=problems_path, pid_splits_path=splits_path)
    assert len(all_records) == 3

    dataset1 = load_dataset1_records(problems_path=problems_path, pid_splits_path=splits_path)
    dataset3 = load_dataset3_records(problems_path=problems_path, pid_splits_path=splits_path)
    dataset4 = load_dataset4_records(problems_path=problems_path, pid_splits_path=splits_path)

    assert len(dataset1) == 1
    assert len(dataset3) == 1
    assert len(dataset4) == 1

    first = dataset1[0]
    assert first.source_dataset == "dataset1"
    assert first.answer_text == "A"
    assert first.source_split == "train"
    assert first.grade == "二年级"
    assert first.subject == "社会科学"
    assert first.topic == "地理"


def test_ragqa_loader_adds_task_and_normalized_fields(tmp_path: Path) -> None:
    header = "Context\tAnswer\tQuestion\n"
    train_row = "ctx1\tans1\tq1\n"
    val_row = "ctx2\tans2\tq2\n"
    test_row = "ctx3\tans3\tq3\n"

    (tmp_path / "train.csv").write_text(header + train_row, encoding="utf-8")
    (tmp_path / "val.csv").write_text(header + val_row, encoding="utf-8")
    (tmp_path / "test.csv").write_text(header + test_row, encoding="utf-8")

    records = load_ragqa_records(data_dir=tmp_path)
    assert len(records) == 3
    assert all(record.source_dataset == "dataset2" for record in records)
    assert all(record.task == RAGQA_TASK_NAME for record in records)
    assert records[0].question == "q1"
    assert records[0].answer_text == "ans1"
    assert records[0].context == "ctx1"
