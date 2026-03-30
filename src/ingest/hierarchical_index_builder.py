from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

import chromadb

from src.config import get_settings
from src.ingest.chunker import chunk_tokens, tokenize
from src.ingest.loaders_ragqa import load_ragqa_records
from src.ingest.loaders_scienceqa import load_scienceqa_records
from src.retrieval import HashEmbedding, create_chroma_client, normalize_chroma_mode
from src.schemas import NormalizedQARecord

PARENT_COLLECTION = "qa_parent_blocks"
RAG_CHILD_COLLECTION = "rag_reasoning_children"
FINETUNE_STEM_COLLECTION = "finetune_question_children"
FINETUNE_EXPLAIN_COLLECTION = "finetune_explanation_children"

INDEX_RAG = "rag_reasoning"
INDEX_FINETUNE_STEM = "finetune_question"
INDEX_FINETUNE_EXPLAIN = "finetune_explanation"

RAG_CONTEXT_CHUNK_SIZE = 220
RAG_CONTEXT_OVERLAP = 40

FINETUNE_STEM_CHUNK_SIZE = 96
FINETUNE_STEM_OVERLAP = 8
FINETUNE_EXPLAIN_DEFAULT_CHUNK_SIZE = 256
FINETUNE_EXPLAIN_DEFAULT_OVERLAP = 40

TASK_CHUNK_POLICY: dict[str, tuple[int, int]] = {
    "closed choice": (240, 40),
    "true-or false": (220, 32),
    "yes or no": (220, 32),
}

RAG_TASK_NAME = "Reasoning Question"
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？.!?])\s+")


@dataclass(slots=True)
class ParentBlock:
    parent_id: str
    text: str
    metadata: dict[str, str | int | float | bool]


@dataclass(slots=True)
class ChildBlock:
    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            normalized[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        else:
            normalized[key] = json.dumps(value, ensure_ascii=False)
    return normalized


def _normalize_text_for_rule_split(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def split_by_sentence_rules(text: str) -> list[str]:
    normalized = _normalize_text_for_rule_split(text)
    if not normalized:
        return []

    parts: list[str] = []
    for line in re.split(r"\n+", normalized):
        line = line.strip()
        if not line:
            continue
        sentence_parts = SENTENCE_SPLIT_PATTERN.split(line)
        for sentence in sentence_parts:
            sentence = sentence.strip()
            if sentence:
                parts.append(sentence)
    return parts


def chunk_with_rules(text: str, chunk_size: int, overlap: int) -> list[str]:
    segments = split_by_sentence_rules(text)
    if not segments:
        return []

    normalized_text = "\n".join(segments)
    token_groups = chunk_tokens(tokenize(normalized_text), chunk_size=chunk_size, overlap=overlap)
    return [" ".join(group).strip() for group in token_groups if group]


def _render_choices(choices: Iterable[str]) -> str:
    values = list(choices)
    if not values:
        return ""
    return "\n".join(f"{idx}. {value}" for idx, value in enumerate(values))


def _join_parts(parts: Iterable[str]) -> str:
    return "\n".join(part.strip() for part in parts if part and part.strip())


def _parent_metadata_base(record: NormalizedQARecord) -> dict[str, str | int | float | bool]:
    return {
        "parent_id": "",
        "dataset": "",
        "source_dataset": record.source_dataset,
        "source_split": record.source_split or "",
        "task": record.task or "",
        "raw_id": record.raw_id or "",
        "record_id": record.record_id,
        "active_version": 1,
        "updated_at": _now_iso(),
    }


def _child_metadata_base(
    *,
    parent_id: str,
    version: int,
    index_name: str,
    chunk_index: int,
    source_dataset: str,
    source_split: str,
) -> dict[str, str | int | float | bool]:
    return {
        "parent_id": parent_id,
        "version": version,
        "index_name": index_name,
        "chunk_index": chunk_index,
        "source_dataset": source_dataset,
        "source_split": source_split,
    }


def _ensure_non_empty_chunks(chunks: list[str], fallback_text: str) -> list[str]:
    if chunks:
        return chunks
    fallback = fallback_text.strip()
    return [fallback] if fallback else [""]


def build_rag_blocks(record: NormalizedQARecord, version: int = 1) -> tuple[ParentBlock, list[ChildBlock]]:
    parent_id = f"rag:{record.record_id}"
    parent_text = _join_parts(
        [
            f"Question: {record.question}",
            f"Context: {record.context}",
            f"Answer: {record.answer_text}",
        ]
    )
    parent_metadata = _parent_metadata_base(record)
    parent_metadata.update(
        {
            "parent_id": parent_id,
            "dataset": "rag_data",
            "task": RAG_TASK_NAME,
            "answer": record.answer_text or "",
            "context_token_count": len(tokenize(record.context)),
            "question_token_count": len(tokenize(record.question)),
        }
    )

    context_chunks = chunk_with_rules(
        text=record.context,
        chunk_size=RAG_CONTEXT_CHUNK_SIZE,
        overlap=RAG_CONTEXT_OVERLAP,
    )
    context_chunks = _ensure_non_empty_chunks(context_chunks, record.context)

    children: list[ChildBlock] = []
    for idx, context_chunk in enumerate(context_chunks):
        child_text = _join_parts(
            [
                f"Question: {record.question}",
                f"Context: {context_chunk}",
            ]
        )
        child_id = f"{parent_id}:{INDEX_RAG}:v{version}:{idx}"
        metadata = _child_metadata_base(
            parent_id=parent_id,
            version=version,
            index_name=INDEX_RAG,
            chunk_index=idx,
            source_dataset=record.source_dataset,
            source_split=record.source_split,
        )
        children.append(
            ChildBlock(
                chunk_id=child_id,
                text=child_text,
                metadata=_normalize_metadata(metadata),
            )
        )

    return ParentBlock(parent_id=parent_id, text=parent_text, metadata=_normalize_metadata(parent_metadata)), children


def _finetune_explain_policy(task: str) -> tuple[int, int]:
    normalized = (task or "").strip().lower()
    return TASK_CHUNK_POLICY.get(
        normalized,
        (FINETUNE_EXPLAIN_DEFAULT_CHUNK_SIZE, FINETUNE_EXPLAIN_DEFAULT_OVERLAP),
    )


def build_finetune_blocks(
    record: NormalizedQARecord,
    version: int = 1,
) -> tuple[ParentBlock, list[ChildBlock], list[ChildBlock]]:
    parent_id = f"finetune:{record.record_id}"
    parent_text = _join_parts(
        [
            f"Question: {record.question}",
            f"Choices:\n{_render_choices(record.choices)}",
            f"AnswerIndex: {record.answer_index if record.answer_index is not None else ''}",
            f"Answer: {record.answer_text}",
            f"Hint: {record.hint}",
            f"Lecture: {record.lecture}",
            f"Solution: {record.solution}",
        ]
    )
    parent_metadata = _parent_metadata_base(record)
    parent_metadata.update(
        {
            "parent_id": parent_id,
            "dataset": "finetune_data",
            "answer": record.answer_text or "",
            "answer_index": record.answer_index if record.answer_index is not None else -1,
            "grade": record.grade or "",
            "subject": record.subject or "",
            "topic": record.topic or "",
            "category": record.category or "",
            "skill": record.skill or "",
            "question_token_count": len(tokenize(record.question)),
            "choices_token_count": len(tokenize(_render_choices(record.choices))),
            "lecture_token_count": len(tokenize(record.lecture)),
            "solution_token_count": len(tokenize(record.solution)),
        }
    )

    stem_text = _join_parts(
        [
            f"Question: {record.question}",
            f"Choices:\n{_render_choices(record.choices)}",
        ]
    )
    stem_chunks = chunk_with_rules(
        text=stem_text,
        chunk_size=FINETUNE_STEM_CHUNK_SIZE,
        overlap=min(FINETUNE_STEM_OVERLAP, 8),
    )
    stem_chunks = _ensure_non_empty_chunks(stem_chunks, stem_text)

    explain_text = _join_parts([f"Lecture: {record.lecture}", f"Solution: {record.solution}"])
    explain_chunk_size, explain_overlap = _finetune_explain_policy(record.task)
    explain_chunks = chunk_with_rules(
        text=explain_text,
        chunk_size=explain_chunk_size,
        overlap=explain_overlap,
    )
    explain_chunks = _ensure_non_empty_chunks(explain_chunks, explain_text)

    stem_children: list[ChildBlock] = []
    for idx, chunk_text in enumerate(stem_chunks):
        child_id = f"{parent_id}:{INDEX_FINETUNE_STEM}:v{version}:{idx}"
        metadata = _child_metadata_base(
            parent_id=parent_id,
            version=version,
            index_name=INDEX_FINETUNE_STEM,
            chunk_index=idx,
            source_dataset=record.source_dataset,
            source_split=record.source_split,
        )
        stem_children.append(
            ChildBlock(
                chunk_id=child_id,
                text=chunk_text,
                metadata=_normalize_metadata(metadata),
            )
        )

    explain_children: list[ChildBlock] = []
    for idx, chunk_text in enumerate(explain_chunks):
        child_id = f"{parent_id}:{INDEX_FINETUNE_EXPLAIN}:v{version}:{idx}"
        metadata = _child_metadata_base(
            parent_id=parent_id,
            version=version,
            index_name=INDEX_FINETUNE_EXPLAIN,
            chunk_index=idx,
            source_dataset=record.source_dataset,
            source_split=record.source_split,
        )
        explain_children.append(
            ChildBlock(
                chunk_id=child_id,
                text=chunk_text,
                metadata=_normalize_metadata(metadata),
            )
        )

    return (
        ParentBlock(parent_id=parent_id, text=parent_text, metadata=_normalize_metadata(parent_metadata)),
        stem_children,
        explain_children,
    )


class HierarchicalChromaIndexer:
    def __init__(self, persist_dir: str | None = None, embedding_dimension: int = 384) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or str(settings.chroma_persist_dir)
        self.client_mode = normalize_chroma_mode(settings.chroma_client_mode)
        self.client = create_chroma_client(
            settings=settings,
            persist_dir_override=self.persist_dir if self.client_mode == "local" else None,
        )
        self.embedder = HashEmbedding(dimension=embedding_dimension)
        self.parent_collection = self.client.get_or_create_collection(PARENT_COLLECTION)
        self.rag_collection = self.client.get_or_create_collection(RAG_CHILD_COLLECTION)
        self.finetune_stem_collection = self.client.get_or_create_collection(FINETUNE_STEM_COLLECTION)
        self.finetune_explain_collection = self.client.get_or_create_collection(FINETUNE_EXPLAIN_COLLECTION)

    def reset_all_collections(self) -> None:
        for name in (
            PARENT_COLLECTION,
            RAG_CHILD_COLLECTION,
            FINETUNE_STEM_COLLECTION,
            FINETUNE_EXPLAIN_COLLECTION,
        ):
            try:
                self.client.delete_collection(name)
            except Exception:
                continue
        self.parent_collection = self.client.get_or_create_collection(PARENT_COLLECTION)
        self.rag_collection = self.client.get_or_create_collection(RAG_CHILD_COLLECTION)
        self.finetune_stem_collection = self.client.get_or_create_collection(FINETUNE_STEM_COLLECTION)
        self.finetune_explain_collection = self.client.get_or_create_collection(FINETUNE_EXPLAIN_COLLECTION)

    @staticmethod
    def _normalize_where(metadata_filter: dict[str, Any]) -> dict[str, Any]:
        items = list(metadata_filter.items())
        if len(items) <= 1:
            return dict(items)
        return {"$and": [{key: value} for key, value in items]}

    @staticmethod
    def _match_parent_filter(parent_meta: dict[str, Any], parent_filter: dict[str, Any]) -> bool:
        if not parent_filter:
            return True
        for key, expected in parent_filter.items():
            actual = parent_meta.get(key)
            if isinstance(expected, dict):
                if "$in" in expected and isinstance(expected["$in"], list):
                    values = {str(v) for v in expected["$in"]}
                    if str(actual) not in values:
                        return False
                    continue
                if "$eq" in expected:
                    if actual != expected["$eq"]:
                        return False
                    continue
                return False
            if actual != expected:
                return False
        return True

    @staticmethod
    def _extract_first(result: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
        ids = result.get("ids", [])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])
        if not ids:
            return None
        first_id = str(ids[0])
        first_doc = str((docs[0] if docs else "") or "")
        first_meta = dict((metas[0] if metas else {}) or {})
        return first_id, first_doc, first_meta

    def _upsert_batch(
        self,
        collection: chromadb.api.models.Collection.Collection,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, str | int | float | bool]],
    ) -> None:
        if not ids:
            return
        embeddings = self.embedder.embed_texts(texts)
        collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    def _children_for_version(
        self,
        collection: chromadb.api.models.Collection.Collection,
        *,
        parent_id: str,
        version: int,
        index_name: str,
    ) -> list[dict[str, Any]]:
        where = self._normalize_where(
            {
                "parent_id": parent_id,
                "version": version,
                "index_name": index_name,
            }
        )
        raw = collection.get(where=where, include=["metadatas", "documents"])
        rows: list[dict[str, Any]] = []
        for chunk_id, doc, meta in zip(
            raw.get("ids", []),
            raw.get("documents", []),
            raw.get("metadatas", []),
        ):
            rows.append(
                {
                    "chunk_id": str(chunk_id),
                    "text": str(doc or ""),
                    "metadata": dict(meta or {}),
                }
            )
        return rows

    def _delete_children_for_version(self, parent_id: str, version: int, is_finetune: bool) -> None:
        if is_finetune:
            collection_and_index = (
                (self.finetune_stem_collection, INDEX_FINETUNE_STEM),
                (self.finetune_explain_collection, INDEX_FINETUNE_EXPLAIN),
            )
        else:
            collection_and_index = ((self.rag_collection, INDEX_RAG),)

        for collection, index_name in collection_and_index:
            rows = self._children_for_version(
                collection,
                parent_id=parent_id,
                version=version,
                index_name=index_name,
            )
            ids = [row["chunk_id"] for row in rows]
            if ids:
                collection.delete(ids=ids)

    def upsert_parent_with_children(
        self,
        *,
        record: NormalizedQARecord,
    ) -> dict[str, Any]:
        is_rag = record.source_dataset == "dataset2"
        parent_id = f"rag:{record.record_id}" if is_rag else f"finetune:{record.record_id}"

        parent_raw = self.parent_collection.get(ids=[parent_id], include=["documents", "metadatas"])
        previous = self._extract_first(parent_raw)
        previous_version = 0
        if previous:
            _, _, prev_meta = previous
            previous_version = int(prev_meta.get("active_version", 0) or 0)
        new_version = previous_version + 1

        if is_rag:
            parent, rag_children = build_rag_blocks(record, version=new_version)
            child_payload = [
                (self.rag_collection, rag_children),
            ]
        else:
            parent, stem_children, explain_children = build_finetune_blocks(record, version=new_version)
            child_payload = [
                (self.finetune_stem_collection, stem_children),
                (self.finetune_explain_collection, explain_children),
            ]

        inserted_child_ids: list[tuple[chromadb.api.models.Collection.Collection, list[str]]] = []
        try:
            for collection, children in child_payload:
                ids = [chunk.chunk_id for chunk in children]
                texts = [chunk.text for chunk in children]
                metas = [chunk.metadata for chunk in children]
                self._upsert_batch(collection, ids, texts, metas)
                inserted_child_ids.append((collection, ids))
        except Exception:
            for collection, ids in inserted_child_ids:
                if ids:
                    collection.delete(ids=ids)
            raise

        parent_meta = dict(parent.metadata)
        parent_meta["active_version"] = new_version
        parent_meta["updated_at"] = _now_iso()
        try:
            self._upsert_batch(
                self.parent_collection,
                [parent.parent_id],
                [parent.text],
                [_normalize_metadata(parent_meta)],
            )
        except Exception:
            for collection, ids in inserted_child_ids:
                if ids:
                    collection.delete(ids=ids)
            raise

        if previous_version > 0:
            self._delete_children_for_version(parent_id=parent.parent_id, version=previous_version, is_finetune=not is_rag)

        return {
            "parent_id": parent.parent_id,
            "previous_version": previous_version,
            "active_version": new_version,
            "is_rag": is_rag,
        }

    def delete_parent_and_children(self, parent_id: str) -> dict[str, Any]:
        parent_raw = self.parent_collection.get(ids=[parent_id], include=["metadatas"])
        previous = self._extract_first(parent_raw)
        if not previous:
            return {"parent_id": parent_id, "deleted": False, "reason": "parent_not_found"}

        _, _, meta = previous
        active_version = int(meta.get("active_version", 0) or 0)
        dataset = str(meta.get("dataset", ""))
        is_finetune = dataset == "finetune_data"

        self._delete_children_for_version(parent_id=parent_id, version=active_version, is_finetune=is_finetune)
        self.parent_collection.delete(ids=[parent_id])
        return {"parent_id": parent_id, "deleted": True, "version": active_version}

    def rebuild_all(
        self,
        *,
        recreate: bool = False,
        batch_size: int = 256,
        max_finetune_records: int | None = None,
        max_rag_records: int | None = None,
        verify_limit: int | None = 2000,
    ) -> dict[str, Any]:
        if recreate:
            self.reset_all_collections()

        finetune_records = load_scienceqa_records()
        rag_records = load_ragqa_records()
        if max_finetune_records and max_finetune_records > 0:
            finetune_records = finetune_records[:max_finetune_records]
        if max_rag_records and max_rag_records > 0:
            rag_records = rag_records[:max_rag_records]

        buffers: dict[str, dict[str, list[Any]]] = {
            PARENT_COLLECTION: {"ids": [], "texts": [], "metas": []},
            RAG_CHILD_COLLECTION: {"ids": [], "texts": [], "metas": []},
            FINETUNE_STEM_COLLECTION: {"ids": [], "texts": [], "metas": []},
            FINETUNE_EXPLAIN_COLLECTION: {"ids": [], "texts": [], "metas": []},
        }
        collection_map = {
            PARENT_COLLECTION: self.parent_collection,
            RAG_CHILD_COLLECTION: self.rag_collection,
            FINETUNE_STEM_COLLECTION: self.finetune_stem_collection,
            FINETUNE_EXPLAIN_COLLECTION: self.finetune_explain_collection,
        }

        def flush(collection_name: str) -> None:
            bucket = buffers[collection_name]
            ids = bucket["ids"]
            if not ids:
                return
            self._upsert_batch(
                collection_map[collection_name],
                ids=ids,
                texts=bucket["texts"],
                metadatas=bucket["metas"],
            )
            bucket["ids"] = []
            bucket["texts"] = []
            bucket["metas"] = []

        def maybe_flush(collection_name: str) -> None:
            if len(buffers[collection_name]["ids"]) >= batch_size:
                flush(collection_name)

        counters: dict[str, Counter[str]] = {
            "records": Counter(),
            "task": Counter(),
            "children": Counter(),
        }
        split_counter: Counter[str] = Counter()

        for record in finetune_records:
            parent, stem_children, explain_children = build_finetune_blocks(record, version=1)

            buffers[PARENT_COLLECTION]["ids"].append(parent.parent_id)
            buffers[PARENT_COLLECTION]["texts"].append(parent.text)
            buffers[PARENT_COLLECTION]["metas"].append(parent.metadata)
            maybe_flush(PARENT_COLLECTION)

            for child in stem_children:
                buffers[FINETUNE_STEM_COLLECTION]["ids"].append(child.chunk_id)
                buffers[FINETUNE_STEM_COLLECTION]["texts"].append(child.text)
                buffers[FINETUNE_STEM_COLLECTION]["metas"].append(child.metadata)
            maybe_flush(FINETUNE_STEM_COLLECTION)

            for child in explain_children:
                buffers[FINETUNE_EXPLAIN_COLLECTION]["ids"].append(child.chunk_id)
                buffers[FINETUNE_EXPLAIN_COLLECTION]["texts"].append(child.text)
                buffers[FINETUNE_EXPLAIN_COLLECTION]["metas"].append(child.metadata)
            maybe_flush(FINETUNE_EXPLAIN_COLLECTION)

            counters["records"]["finetune_data"] += 1
            counters["task"][record.task or ""] += 1
            counters["children"][INDEX_FINETUNE_STEM] += len(stem_children)
            counters["children"][INDEX_FINETUNE_EXPLAIN] += len(explain_children)
            split_counter[f"finetune:{record.source_split or ''}"] += 1

        for record in rag_records:
            parent, rag_children = build_rag_blocks(record, version=1)

            buffers[PARENT_COLLECTION]["ids"].append(parent.parent_id)
            buffers[PARENT_COLLECTION]["texts"].append(parent.text)
            buffers[PARENT_COLLECTION]["metas"].append(parent.metadata)
            maybe_flush(PARENT_COLLECTION)

            for child in rag_children:
                buffers[RAG_CHILD_COLLECTION]["ids"].append(child.chunk_id)
                buffers[RAG_CHILD_COLLECTION]["texts"].append(child.text)
                buffers[RAG_CHILD_COLLECTION]["metas"].append(child.metadata)
            maybe_flush(RAG_CHILD_COLLECTION)

            counters["records"]["rag_data"] += 1
            counters["task"][RAG_TASK_NAME] += 1
            counters["children"][INDEX_RAG] += len(rag_children)
            split_counter[f"rag:{record.source_split or ''}"] += 1

        for name in buffers:
            flush(name)

        collection_counts = {
            PARENT_COLLECTION: int(self.parent_collection.count()),
            RAG_CHILD_COLLECTION: int(self.rag_collection.count()),
            FINETUNE_STEM_COLLECTION: int(self.finetune_stem_collection.count()),
            FINETUNE_EXPLAIN_COLLECTION: int(self.finetune_explain_collection.count()),
        }

        expected_counts = {
            PARENT_COLLECTION: counters["records"]["finetune_data"] + counters["records"]["rag_data"],
            RAG_CHILD_COLLECTION: counters["children"][INDEX_RAG],
            FINETUNE_STEM_COLLECTION: counters["children"][INDEX_FINETUNE_STEM],
            FINETUNE_EXPLAIN_COLLECTION: counters["children"][INDEX_FINETUNE_EXPLAIN],
        }
        count_consistency = {
            name: {
                "expected": int(expected_counts[name]),
                "actual": int(collection_counts[name]),
                "match": int(expected_counts[name]) == int(collection_counts[name]),
            }
            for name in expected_counts
        }

        consistency = self.verify_active_versions(limit_parent=verify_limit)
        return {
            "records": dict(counters["records"]),
            "task_distribution": dict(counters["task"]),
            "children": dict(counters["children"]),
            "split_distribution": dict(split_counter),
            "collections": collection_counts,
            "count_consistency": count_consistency,
            "consistency": consistency,
            "config": {
                "rag_context_chunk": [RAG_CONTEXT_CHUNK_SIZE, RAG_CONTEXT_OVERLAP],
                "finetune_question_chunk": [FINETUNE_STEM_CHUNK_SIZE, FINETUNE_STEM_OVERLAP],
                "finetune_explain_default_chunk": [
                    FINETUNE_EXPLAIN_DEFAULT_CHUNK_SIZE,
                    FINETUNE_EXPLAIN_DEFAULT_OVERLAP,
                ],
                "task_chunk_policy": TASK_CHUNK_POLICY,
                "batch_size": batch_size,
                "verify_limit": verify_limit,
            },
        }

    def verify_active_versions(self, limit_parent: int | None = None) -> dict[str, Any]:
        issues: list[dict[str, Any]] = []
        checked = 0
        per_dataset = Counter()
        page_size = 1000
        offset = 0

        while True:
            remaining = None if limit_parent is None else max(limit_parent - checked, 0)
            if remaining == 0:
                break
            this_limit = page_size if remaining is None else min(page_size, remaining)

            parents = self.parent_collection.get(
                include=["metadatas"],
                limit=this_limit,
                offset=offset,
            )
            parent_ids = parents.get("ids", [])
            parent_metas = parents.get("metadatas", [])
            if not parent_ids:
                break

            for parent_id, metadata in zip(parent_ids, parent_metas):
                checked += 1
                meta = dict(metadata or {})
                dataset = str(meta.get("dataset", ""))
                active_version = int(meta.get("active_version", 0) or 0)
                per_dataset[dataset] += 1

                if dataset == "rag_data":
                    rows = self._children_for_version(
                        self.rag_collection,
                        parent_id=str(parent_id),
                        version=active_version,
                        index_name=INDEX_RAG,
                    )
                    if not rows:
                        issues.append(
                            {
                                "parent_id": str(parent_id),
                                "dataset": dataset,
                                "version": active_version,
                                "missing_index": INDEX_RAG,
                            }
                        )
                    continue

                if dataset == "finetune_data":
                    stem_rows = self._children_for_version(
                        self.finetune_stem_collection,
                        parent_id=str(parent_id),
                        version=active_version,
                        index_name=INDEX_FINETUNE_STEM,
                    )
                    explain_rows = self._children_for_version(
                        self.finetune_explain_collection,
                        parent_id=str(parent_id),
                        version=active_version,
                        index_name=INDEX_FINETUNE_EXPLAIN,
                    )
                    if not stem_rows:
                        issues.append(
                            {
                                "parent_id": str(parent_id),
                                "dataset": dataset,
                                "version": active_version,
                                "missing_index": INDEX_FINETUNE_STEM,
                            }
                        )
                    if not explain_rows:
                        issues.append(
                            {
                                "parent_id": str(parent_id),
                                "dataset": dataset,
                                "version": active_version,
                                "missing_index": INDEX_FINETUNE_EXPLAIN,
                            }
                        )
            offset += len(parent_ids)

        return {
            "checked_parents": checked,
            "dataset_distribution": dict(per_dataset),
            "issue_count": len(issues),
            "issues": issues[:50],
        }

    def query_children_then_merge_parent(
        self,
        *,
        query_text: str,
        index_name: str,
        top_k: int = 5,
        parent_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if index_name == INDEX_RAG:
            collection = self.rag_collection
        elif index_name == INDEX_FINETUNE_STEM:
            collection = self.finetune_stem_collection
        elif index_name == INDEX_FINETUNE_EXPLAIN:
            collection = self.finetune_explain_collection
        else:
            return {"rows": [], "vector_query_elapsed_ms": 0.0}

        query_embedding = self.embedder.embed_one(query_text)
        query_started = time.perf_counter()
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=max(top_k * 5, top_k),
            include=["documents", "metadatas", "distances"],
        )
        vector_query_elapsed_ms = round((time.perf_counter() - query_started) * 1000.0, 3)
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        scored_hits: list[dict[str, Any]] = []
        parent_cache: dict[str, dict[str, Any]] = {}
        parent_filter = parent_filter or {}

        # Batch load parent blocks to avoid N tiny random reads (very slow on bind-mounted volumes).
        unique_parent_ids: list[str] = []
        seen_parent_ids: set[str] = set()
        for meta in metas:
            child_meta = dict(meta or {})
            parent_id = str(child_meta.get("parent_id", "")).strip()
            if not parent_id or parent_id in seen_parent_ids:
                continue
            seen_parent_ids.add(parent_id)
            unique_parent_ids.append(parent_id)

        parent_batch_size = 512
        for offset in range(0, len(unique_parent_ids), parent_batch_size):
            batch_ids = unique_parent_ids[offset : offset + parent_batch_size]
            parent_raw = self.parent_collection.get(ids=batch_ids, include=["documents", "metadatas"])
            parent_ids = parent_raw.get("ids", []) or []
            parent_docs = parent_raw.get("documents", []) or []
            parent_metas = parent_raw.get("metadatas", []) or []
            for parent_id, parent_doc, parent_meta in zip(parent_ids, parent_docs, parent_metas):
                pid = str(parent_id or "").strip()
                if not pid:
                    continue
                parent_cache[pid] = {
                    "parent_text": str(parent_doc or ""),
                    "parent_metadata": dict(parent_meta or {}),
                }

        for chunk_id, doc, meta, distance in zip(ids, docs, metas, distances):
            child_meta = dict(meta or {})
            parent_id = str(child_meta.get("parent_id", ""))
            if not parent_id:
                continue

            parent_info = parent_cache.get(parent_id)
            if parent_info is None:
                continue
            parent_meta = dict(parent_info["parent_metadata"])
            if not self._match_parent_filter(parent_meta, parent_filter):
                continue

            scored_hits.append(
                {
                    "chunk_id": str(chunk_id),
                    "chunk_text": str(doc or ""),
                    "chunk_metadata": child_meta,
                    "distance": float(distance),
                    "score": max(0.0, min(1.0, 1.0 - (float(distance) / 2.0))),
                    "parent_id": parent_id,
                    "parent_metadata": parent_meta,
                    "parent_text": str(parent_info["parent_text"]),
                }
            )

        scored_hits.sort(key=lambda item: item["distance"])
        return {
            "rows": scored_hits[:top_k],
            "vector_query_elapsed_ms": vector_query_elapsed_ms,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build parent-child hierarchical indexes in Chroma.")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate all hierarchical collections.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for upsert.")
    parser.add_argument(
        "--max-finetune-records",
        type=int,
        default=None,
        help="Optional cap for finetune_data records.",
    )
    parser.add_argument(
        "--max-rag-records",
        type=int,
        default=None,
        help="Optional cap for rag_data records.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run consistency verification without rebuilding.",
    )
    parser.add_argument(
        "--verify-limit",
        type=int,
        default=2000,
        help="How many parent blocks to verify for active-version consistency. Use <=0 for full scan.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    indexer = HierarchicalChromaIndexer()
    if args.verify_only:
        limit = None if (args.verify_limit is not None and args.verify_limit <= 0) else args.verify_limit
        summary = indexer.verify_active_versions(limit_parent=limit)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    verify_limit = None if (args.verify_limit is not None and args.verify_limit <= 0) else args.verify_limit
    summary = indexer.rebuild_all(
        recreate=args.recreate,
        batch_size=args.batch_size,
        max_finetune_records=args.max_finetune_records,
        max_rag_records=args.max_rag_records,
        verify_limit=verify_limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
