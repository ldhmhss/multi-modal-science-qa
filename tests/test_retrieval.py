from __future__ import annotations

from src.ingest.hierarchical_index_builder import HierarchicalChromaIndexer, RAG_TASK_NAME
from src.ingest.loaders_scienceqa import SCIENCEQA_TASK_TRUE_FALSE, SCIENCEQA_TASK_YES_NO
from src.retrieval import ChromaVectorClient
from src.retrieval.metadata_filter import build_metadata_filter
from src.retrieval.retriever import Retriever
from src.schemas import NormalizedQARecord


def test_retriever_returns_hits(tmp_path) -> None:
    persist_dir = tmp_path / "chroma"
    client = ChromaVectorClient(persist_dir=str(persist_dir), collection_name="retrieval_test")
    client.reset_collection()
    client.upsert(
        ids=["id-1", "id-2"],
        texts=["the map shows north and south", "social media election campaign topic"],
        metadatas=[{"topic": "geography"}, {"topic": "politics"}],
    )

    retriever = Retriever(client=client)
    hits = retriever.retrieve("north map direction", top_k=2, threshold=0.0)
    assert len(hits) >= 1
    assert "chunk_id" in hits[0]
    assert "score" in hits[0]
    stats = retriever.get_cache_stats()
    assert stats["enabled"] is True


def test_retriever_cache_hit(tmp_path) -> None:
    persist_dir = tmp_path / "chroma_cache"
    client = ChromaVectorClient(persist_dir=str(persist_dir), collection_name="retrieval_cache_test")
    client.reset_collection()
    client.upsert(
        ids=["id-1"],
        texts=["the map shows north and south"],
        metadatas=[{"topic": "geography"}],
    )
    retriever = Retriever(client=client)
    retriever.clear_cache()
    _ = retriever.retrieve("north map direction", top_k=2, threshold=0.0)
    _ = retriever.retrieve("north map direction", top_k=2, threshold=0.0)
    stats = retriever.get_cache_stats()
    assert stats["hit"] >= 1


def test_build_metadata_filter_by_need_type() -> None:
    f1 = build_metadata_filter(
        need_type="need1",
        user_question="请回答这道二年级地理题",
    )
    assert f1.get("grade") == "grade2"
    assert f1.get("subject") == "social science"

    f2 = build_metadata_filter(
        need_type="need2",
        user_question="为什么",
        context_data={"grade": "三年级", "subject": "科学"},
    )
    assert f2 == {}

    f3 = build_metadata_filter(
        need_type="need3",
        user_question="这道题再解释一下",
        rewritten_question="请解释二年级地理地图题",
        context_data={"subject": "社会科学"},
    )
    assert f3.get("subject") in {"社会科学", "social science"}


def test_build_metadata_filter_generate_with_english_fields() -> None:
    question = (
        "出一道grade: grade12\n"
        "subject: language arts\n"
        "topic: writing strategies\n"
        "category: sentences fragments and run ons的题目"
    )
    f = build_metadata_filter(
        intent="generate_question_rag",
        user_question=question,
    )
    assert f.get("dataset") == "finetune_data"
    assert f.get("grade") == "grade12"
    assert f.get("subject") == "language science"
    assert f.get("topic") == "writing-strategies"
    assert f.get("category") == "Sentences, fragments, and run-ons"
    task = f.get("task")
    assert isinstance(task, dict)
    assert "$in" in task


def test_retrieve_with_policy(tmp_path) -> None:
    persist_dir = tmp_path / "chroma_policy"
    client = ChromaVectorClient(persist_dir=str(persist_dir), collection_name="retrieval_policy_test")
    client.reset_collection()
    client.upsert(
        ids=["p1"],
        texts=["west virginia is the most north"],
        metadatas=[{"subject": "地理"}],
    )
    retriever = Retriever(client=client)
    result = retriever.retrieve_with_policy("north state", top_k=1, threshold=0.0)
    assert "hits" in result
    assert "policy" in result
    assert result["policy"]["action"] in {"answer", "fallback", "reject"}


def test_retrieve_with_policy_generate_has_hits_forces_answer(tmp_path) -> None:
    persist_dir = tmp_path / "chroma_generate_policy"
    client = ChromaVectorClient(persist_dir=str(persist_dir), collection_name="retrieval_generate_policy_test")
    client.reset_collection()
    client.upsert(
        ids=["g1"],
        texts=["Which sentence is a fragment?"],
        metadatas=[{"dataset": "finetune_data", "task": "closed choice", "grade": "grade12", "subject": "language science"}],
    )
    retriever = Retriever(client=client)
    result = retriever.retrieve_with_policy(
        query="completely unrelated query tokens zzz qqq",
        top_k=3,
        threshold=0.0,
        intent="generate_question_rag",
        need_type="need4",
        question_type="other",
        metadata_filter={"dataset": "finetune_data", "task": "closed choice", "grade": "grade12"},
    )
    assert len(result["hits"]) >= 1
    assert result["policy"]["action"] == "answer"


def test_retriever_hierarchical_parent_merge_and_filter(tmp_path) -> None:
    indexer = HierarchicalChromaIndexer(persist_dir=str(tmp_path / "hierarchical_chroma"))
    indexer.reset_all_collections()

    finetune_record = NormalizedQARecord(
        record_id="dataset1-1",
        source_dataset="dataset1",
        source_split="train",
        task="closed choice",
        question="Which planet is known as the Red Planet?",
        choices=["Earth", "Mars", "Jupiter", "Venus"],
        answer_index=1,
        answer_text="Mars",
        lecture="Mars is often called the Red Planet because of iron oxide.",
        solution="The correct option is Mars.",
        grade="grade8",
        subject="science",
        topic="astronomy",
        raw_id="1",
    )
    rag_record = NormalizedQARecord(
        record_id="dataset2-train-1",
        source_dataset="dataset2",
        source_split="train",
        task="question answering",
        question="Why are leaves green?",
        answer_text="Because chlorophyll reflects green light.",
        context="Chlorophyll absorbs red and blue wavelengths during photosynthesis.",
        raw_id="1",
    )
    indexer.upsert_parent_with_children(record=finetune_record)
    indexer.upsert_parent_with_children(record=rag_record)

    retriever = Retriever(hierarchical_indexer=indexer, use_hierarchical=True)

    choice_hits = retriever.retrieve(
        query="Which option says Mars is the Red Planet?",
        top_k=3,
        threshold=0.0,
        need_type="need1",
        question_type="choice",
        metadata_filter={"grade": "grade8"},
    )
    assert len(choice_hits) >= 1
    assert choice_hits[0]["parent_id"].startswith("finetune:")
    assert choice_hits[0]["metadata"]["grade"] == "grade8"
    assert choice_hits[0]["index_name"] in {"finetune_question", "finetune_explanation"}
    assert "Answer:" in choice_hits[0]["text"]

    rag_hits = retriever.retrieve(
        query="chlorophyll photosynthesis absorbs red and blue",
        top_k=3,
        threshold=0.0,
        need_type="need1",
        question_type="reasoning",
    )
    assert len(rag_hits) >= 1
    assert rag_hits[0]["parent_id"].startswith("rag:")
    assert rag_hits[0]["index_name"] == "rag_reasoning"


def test_retriever_binary_unified_filter(tmp_path) -> None:
    indexer = HierarchicalChromaIndexer(persist_dir=str(tmp_path / "hierarchical_binary"))
    indexer.reset_all_collections()

    yesno_record = NormalizedQARecord(
        record_id="dataset4-1",
        source_dataset="dataset4",
        source_split="train",
        task=SCIENCEQA_TASK_YES_NO,
        question="Is this a sentence fragment?",
        choices=["no", "yes"],
        answer_index=1,
        answer_text="yes",
        solution="It is a fragment because it lacks a complete predicate.",
        raw_id="1",
    )
    tf_record = NormalizedQARecord(
        record_id="dataset3-1",
        source_dataset="dataset3",
        source_split="train",
        task=SCIENCEQA_TASK_TRUE_FALSE,
        question="True or False: Jupiter is larger than Mars.",
        choices=["true", "false"],
        answer_index=0,
        answer_text="true",
        solution="Jupiter is much larger than Mars.",
        raw_id="1",
    )
    choice_record = NormalizedQARecord(
        record_id="dataset1-1",
        source_dataset="dataset1",
        source_split="train",
        task="closed choice",
        question="Which state is farthest north?",
        choices=["West Virginia", "Louisiana", "Arizona", "Oklahoma"],
        answer_index=0,
        answer_text="West Virginia",
        raw_id="1",
    )

    indexer.upsert_parent_with_children(record=yesno_record)
    indexer.upsert_parent_with_children(record=tf_record)
    indexer.upsert_parent_with_children(record=choice_record)

    retriever = Retriever(hierarchical_indexer=indexer, use_hierarchical=True)
    hits = retriever.retrieve(
        query="true or false and yes or no sentence fragment",
        top_k=8,
        threshold=0.0,
        need_type="need1",
        question_type="binary",
    )
    assert len(hits) >= 1
    assert all(
        str(hit.get("metadata", {}).get("task", ""))
        in {SCIENCEQA_TASK_YES_NO, SCIENCEQA_TASK_TRUE_FALSE, RAG_TASK_NAME}
        for hit in hits
    )


def test_retriever_binary_question_can_retrieve_rag_data(tmp_path) -> None:
    indexer = HierarchicalChromaIndexer(persist_dir=str(tmp_path / "hierarchical_binary_rag"))
    indexer.reset_all_collections()

    rag_record = NormalizedQARecord(
        record_id="dataset2-train-2",
        source_dataset="dataset2",
        source_split="train",
        task="question answering",
        question="Does the Earth orbit the Sun?",
        answer_text="Yes, the Earth orbits the Sun.",
        context="The Earth revolves around the Sun once every year.",
        raw_id="2",
    )
    indexer.upsert_parent_with_children(record=rag_record)

    retriever = Retriever(hierarchical_indexer=indexer, use_hierarchical=True)
    hits = retriever.retrieve(
        query="Does the Earth orbit the Sun?",
        top_k=5,
        threshold=0.0,
        need_type="need1",
        question_type="binary",
    )
    assert len(hits) >= 1
    assert any(str(hit.get("metadata", {}).get("task", "")) == RAG_TASK_NAME for hit in hits)
