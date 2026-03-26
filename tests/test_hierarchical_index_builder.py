from __future__ import annotations

from src.ingest.hierarchical_index_builder import (
    INDEX_FINETUNE_EXPLAIN,
    INDEX_FINETUNE_STEM,
    INDEX_RAG,
    HierarchicalChromaIndexer,
    build_finetune_blocks,
    build_rag_blocks,
)
from src.schemas import NormalizedQARecord


def _make_finetune_record(question: str = "Q1") -> NormalizedQARecord:
    return NormalizedQARecord(
        record_id="dataset1-1",
        source_dataset="dataset1",
        source_split="train",
        task="closed choice",
        question=question,
        choices=["A", "B", "C"],
        answer_index=1,
        answer_text="B",
        lecture="L1. L2.",
        solution="S1. S2.",
        grade="grade8",
        subject="natural science",
        topic="earth-science",
        skill="Analyze data",
        raw_id="1",
    )


def _make_rag_record() -> NormalizedQARecord:
    return NormalizedQARecord(
        record_id="dataset2-train-1",
        source_dataset="dataset2",
        source_split="train",
        task="question answering",
        question="What is this about?",
        answer_text="Campaign",
        context="This is sentence one.\nThis is sentence two.",
        raw_id="1",
    )


def test_build_blocks_shapes() -> None:
    rag_parent, rag_children = build_rag_blocks(_make_rag_record())
    assert rag_parent.parent_id.startswith("rag:")
    assert len(rag_children) >= 1
    assert all("parent_id" in child.metadata for child in rag_children)
    assert all(child.metadata["index_name"] == INDEX_RAG for child in rag_children)

    finetune_parent, stem_children, explain_children = build_finetune_blocks(_make_finetune_record())
    assert finetune_parent.parent_id.startswith("finetune:")
    assert len(stem_children) >= 1
    assert len(explain_children) >= 1
    assert all(child.metadata["index_name"] == INDEX_FINETUNE_STEM for child in stem_children)
    assert all(child.metadata["index_name"] == INDEX_FINETUNE_EXPLAIN for child in explain_children)


def test_atomic_upsert_keeps_active_version_complete(tmp_path) -> None:
    indexer = HierarchicalChromaIndexer(persist_dir=str(tmp_path / "chroma"))
    indexer.reset_all_collections()

    first = _make_finetune_record(question="Q-1")
    first_result = indexer.upsert_parent_with_children(record=first)
    assert first_result["active_version"] == 1

    second = _make_finetune_record(question="Q-2")
    second_result = indexer.upsert_parent_with_children(record=second)
    assert second_result["previous_version"] == 1
    assert second_result["active_version"] == 2

    parent_id = "finetune:dataset1-1"
    stem_v2 = indexer._children_for_version(
        indexer.finetune_stem_collection,
        parent_id=parent_id,
        version=2,
        index_name=INDEX_FINETUNE_STEM,
    )
    explain_v2 = indexer._children_for_version(
        indexer.finetune_explain_collection,
        parent_id=parent_id,
        version=2,
        index_name=INDEX_FINETUNE_EXPLAIN,
    )
    stem_v1 = indexer._children_for_version(
        indexer.finetune_stem_collection,
        parent_id=parent_id,
        version=1,
        index_name=INDEX_FINETUNE_STEM,
    )
    explain_v1 = indexer._children_for_version(
        indexer.finetune_explain_collection,
        parent_id=parent_id,
        version=1,
        index_name=INDEX_FINETUNE_EXPLAIN,
    )

    assert len(stem_v2) >= 1
    assert len(explain_v2) >= 1
    assert stem_v1 == []
    assert explain_v1 == []


def test_delete_parent_and_children(tmp_path) -> None:
    indexer = HierarchicalChromaIndexer(persist_dir=str(tmp_path / "chroma"))
    indexer.reset_all_collections()

    record = _make_rag_record()
    result = indexer.upsert_parent_with_children(record=record)
    assert result["active_version"] == 1

    parent_id = "rag:dataset2-train-1"
    delete_result = indexer.delete_parent_and_children(parent_id)
    assert delete_result["deleted"] is True

    parent_get = indexer.parent_collection.get(ids=[parent_id], include=["metadatas"])
    assert parent_get.get("ids", []) == []

    rag_children = indexer._children_for_version(
        indexer.rag_collection,
        parent_id=parent_id,
        version=1,
        index_name=INDEX_RAG,
    )
    assert rag_children == []
