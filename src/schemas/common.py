from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DatasetName = Literal["dataset1", "dataset2", "dataset3", "dataset4"]


class NormalizedQARecord(BaseModel):
    """Unified record schema used by all ingest loaders."""

    record_id: str
    source_dataset: DatasetName
    source_split: str = ""
    task: str

    question: str
    choices: list[str] = Field(default_factory=list)
    answer_index: int | None = None
    answer_text: str = ""

    context: str = ""
    hint: str = ""
    image: str = ""
    lecture: str = ""
    solution: str = ""

    grade: str = ""
    subject: str = ""
    topic: str = ""
    category: str = ""
    skill: str = ""

    raw_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
