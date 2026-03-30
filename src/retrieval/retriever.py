from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from src.agent_fallback import decide_retrieval_action
from src.config import get_settings
from src.ingest.hierarchical_index_builder import (
    INDEX_FINETUNE_EXPLAIN,
    INDEX_FINETUNE_STEM,
    INDEX_RAG,
    RAG_TASK_NAME,
    HierarchicalChromaIndexer,
)
from src.ingest.loaders_scienceqa import (
    SCIENCEQA_TASK_CLOSED_CHOICE,
    SCIENCEQA_TASK_TRUE_FALSE,
    SCIENCEQA_TASK_YES_NO,
)
from src.retrieval import ChromaVectorClient
from src.retrieval.metadata_filter import build_metadata_filter


@dataclass(slots=True)
class _CacheEntry:
    value: list[dict[str, Any]]
    expire_at: float


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_MC_MARKER_PATTERN = re.compile(r"(?i)\b([a-h]|[0-9]+)\s*[\)\.\:\-]\s*")


class Retriever:
    def __init__(
        self,
        client: ChromaVectorClient | None = None,
        *,
        hierarchical_indexer: HierarchicalChromaIndexer | None = None,
        use_hierarchical: bool | None = None,
    ) -> None:
        self.client: ChromaVectorClient | None = None
        self.hierarchical_indexer: HierarchicalChromaIndexer | None = None

        if client is not None:
            self.client = client
        else:
            prefer_hierarchical = use_hierarchical if use_hierarchical is not None else True
            if prefer_hierarchical:
                candidate = hierarchical_indexer or HierarchicalChromaIndexer()
                self.hierarchical_indexer = candidate
            else:
                self.client = ChromaVectorClient()

        self.settings = get_settings()
        self.cache_enabled = bool(self.settings.retrieval_cache_enabled)
        self.cache_ttl_seconds = max(1, int(self.settings.retrieval_cache_ttl_seconds))
        self.cache_max_size = max(1, int(self.settings.retrieval_cache_max_size))
        self._cache: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_hit = 0
        self._cache_miss = 0

    def _make_cache_key(
        self,
        *,
        query: str,
        top_k: int,
        threshold: float,
        intent: str,
        need_type: str,
        question_type: str,
        task: str,
        index_sequence: list[str],
        metadata_filter: dict[str, Any] | None,
    ) -> str:
        payload = {
            "mode": "hierarchical" if self.hierarchical_indexer is not None else "legacy",
            "query": query,
            "top_k": top_k,
            "threshold": round(float(threshold), 6),
            "intent": intent,
            "need_type": need_type,
            "question_type": question_type,
            "task": task,
            "index_sequence": index_sequence,
            "metadata_filter": metadata_filter or {},
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _cache_get(self, key: str) -> list[dict[str, Any]] | None:
        if not self.cache_enabled:
            return None
        now = time.time()
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                self._cache_miss += 1
                return None
            if entry.expire_at < now:
                self._cache.pop(key, None)
                self._cache_miss += 1
                return None
            self._cache.move_to_end(key)
            self._cache_hit += 1
            return entry.value

    def _cache_set(self, key: str, value: list[dict[str, Any]]) -> None:
        if not self.cache_enabled:
            return
        expire_at = time.time() + self.cache_ttl_seconds
        with self._cache_lock:
            self._cache[key] = _CacheEntry(value=value, expire_at=expire_at)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_max_size:
                self._cache.popitem(last=False)

    def get_cache_stats(self) -> dict[str, Any]:
        with self._cache_lock:
            total = self._cache_hit + self._cache_miss
            hit_ratio = (self._cache_hit / total) if total else 0.0
            return {
                "enabled": self.cache_enabled,
                "size": len(self._cache),
                "max_size": self.cache_max_size,
                "ttl_seconds": self.cache_ttl_seconds,
                "hit": self._cache_hit,
                "miss": self._cache_miss,
                "hit_ratio": round(hit_ratio, 6),
            }

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()
            self._cache_hit = 0
            self._cache_miss = 0

    @staticmethod
    def _has_hierarchical_data(indexer: HierarchicalChromaIndexer) -> bool:
        try:
            parent_count = int(indexer.parent_collection.count())
            rag_count = int(indexer.rag_collection.count())
            stem_count = int(indexer.finetune_stem_collection.count())
            explain_count = int(indexer.finetune_explain_collection.count())
        except Exception:  # noqa: BLE001
            return False
        return (parent_count + rag_count + stem_count + explain_count) > 0

    @staticmethod
    def _is_version_consistent(child_meta: dict[str, Any], parent_meta: dict[str, Any]) -> bool:
        child_version = child_meta.get("version")
        active_version = parent_meta.get("active_version")
        if child_version is None or active_version is None:
            return True
        try:
            return int(child_version) == int(active_version)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _normalize_question_type(question_type: str) -> str:
        value = (question_type or "").strip().lower()
        aliases = {
            "choice": "multiple_choice",
            "mcq": "multiple_choice",
            "multiple-choice": "multiple_choice",
            "yes_no": "binary",
            "true_false": "binary",
            "truefalse": "binary",
            "reasoning": "reasoning_reading",
            "reading": "reasoning_reading",
        }
        return aliases.get(value, value)

    @staticmethod
    def _normalize_task_name(task: str) -> str:
        return " ".join((task or "").strip().lower().split())

    @staticmethod
    def _compact_task_name(task: str) -> str:
        return " ".join((task or "").strip().split())

    @classmethod
    def _rag_task_aliases(cls) -> list[str]:
        # Keep both legacy and current labels to remain compatible with old/new indexes.
        candidates = [
            RAG_TASK_NAME,
            "Reasoning Question",
            "reasoning question",
            "Question Answering",
            "question answering",
            "问答类",
        ]
        deduped: list[str] = []
        for item in candidates:
            value = cls._compact_task_name(item)
            if value and value not in deduped:
                deduped.append(value)
        return deduped

    @classmethod
    def _is_rag_task(cls, normalized_task: str) -> bool:
        normalized_aliases = {cls._normalize_task_name(item) for item in cls._rag_task_aliases()}
        return normalized_task in normalized_aliases

    @classmethod
    def _build_task_filter(
        cls,
        *,
        metadata_filter: dict[str, Any] | None,
        task: str,
    ) -> dict[str, Any] | None:
        compact_task = cls._compact_task_name(task)
        if not compact_task:
            return metadata_filter
        merged = dict(metadata_filter or {})
        if cls._is_rag_task(cls._normalize_task_name(compact_task)):
            merged["task"] = {"$in": cls._rag_task_aliases()}
        else:
            merged["task"] = compact_task
        return merged

    @staticmethod
    def _extract_mc_stem_and_options(text: str) -> tuple[str, list[str]]:
        clean = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not clean:
            return "", []

        marker_matches = list(_MC_MARKER_PATTERN.finditer(clean))
        if len(marker_matches) >= 2:
            stem = clean[: marker_matches[0].start()].strip(" \n\t:,-")
            options: list[str] = []
            for idx, match in enumerate(marker_matches):
                start = match.end()
                end = marker_matches[idx + 1].start() if idx + 1 < len(marker_matches) else len(clean)
                option = clean[start:end].strip(" \n\t,;[]'\"")
                if option:
                    options.append(option)
            return stem, options

        if "?" in clean:
            stem_part, tail = clean.split("?", 1)
            candidates = [part.strip(" \n\t,;[]'\"") for part in tail.split(",")]
            options = [item for item in candidates if item]
            if len(options) >= 2:
                return f"{stem_part.strip()}?", options
        return clean, []

    @staticmethod
    def _format_mc_as_canonical_query(stem: str, options: list[str]) -> str:
        normalized_stem = re.sub(r"(?is)^(question)\s*:\s*", "", stem or "").strip()
        lines = [f"Question: {normalized_stem or stem}".strip()]
        if options:
            lines.append("Choices:")
            for idx, option in enumerate(options):
                lines.append(f"{idx}. {option}")
        return "\n".join(line for line in lines if line.strip()).strip()

    @classmethod
    def _build_query_variants(cls, *, query: str, question_type: str) -> list[str]:
        base = " ".join(str(query or "").split())
        if not base:
            return [""]

        variants: list[str] = [base]
        normalized_qtype = cls._normalize_question_type(question_type)
        if normalized_qtype == "multiple_choice":
            stem, options = cls._extract_mc_stem_and_options(base)
            if options:
                canonical = cls._format_mc_as_canonical_query(stem, options)
                if canonical and canonical not in variants:
                    variants.append(canonical)
                with_choice_prefix = f"{stem}\nChoices: " + ", ".join(options)
                with_choice_prefix = " ".join(with_choice_prefix.split())
                if with_choice_prefix not in variants:
                    variants.append(with_choice_prefix)
        return variants

    @staticmethod
    def _tokenize_for_overlap(text: str) -> set[str]:
        return {tok for tok in _TOKEN_PATTERN.findall((text or "").lower()) if len(tok) >= 2}

    @classmethod
    def _mc_bonus(cls, *, query_variants: list[str], hit_text: str) -> float:
        if not query_variants:
            return 0.0
        stem, options = cls._extract_mc_stem_and_options(query_variants[-1])
        text = (hit_text or "").lower()
        bonus = 0.0
        stem_low = stem.lower().strip()
        if stem_low and stem_low in text:
            bonus += 0.12
        if options:
            matched = sum(1 for option in options if option.lower() in text)
            bonus += min(0.15, 0.03 * matched)
        return bonus

    @classmethod
    def _rerank_hits(
        cls,
        *,
        hits: list[dict[str, Any]],
        query_variants: list[str],
        question_type: str,
    ) -> list[dict[str, Any]]:
        if not hits:
            return []
        query_tokens: set[str] = set()
        for variant in query_variants:
            query_tokens.update(cls._tokenize_for_overlap(variant))

        normalized_qtype = cls._normalize_question_type(question_type)
        reranked: list[dict[str, Any]] = []
        for hit in hits:
            raw_score = float(hit.get("score", 0.0))
            text = str(hit.get("chunk_text", "") or hit.get("text", ""))
            hit_tokens = cls._tokenize_for_overlap(text)
            overlap = (len(query_tokens & hit_tokens) / len(query_tokens)) if query_tokens else 0.0
            bonus = cls._mc_bonus(query_variants=query_variants, hit_text=text) if normalized_qtype == "multiple_choice" else 0.0
            rerank_score = min(1.0, max(0.0, raw_score * 0.75 + overlap * 0.25 + bonus))

            payload = dict(hit)
            payload["raw_score"] = raw_score
            payload["overlap_score"] = round(overlap, 6)
            payload["score"] = rerank_score
            reranked.append(payload)

        reranked.sort(key=lambda item: (-float(item.get("score", 0.0)), float(item.get("distance", 0.0))))
        return reranked

    @classmethod
    def _select_index_sequence(
        cls,
        *,
        intent: str,
        need_type: str,
        question_type: str,
        task: str = "",
    ) -> list[str]:
        normalized_intent = (intent or "").strip().lower()
        if not normalized_intent:
            normalized_intent = {
                "need1": "solve_question_rag",
                "need2": "solve_question_rag",
                "need3": "follow_up_with_coreference",
                "need4": "generate_question_rag",
            }.get((need_type or "").strip().lower(), "other")
        normalized_qtype = cls._normalize_question_type(question_type)
        normalized_task = cls._normalize_task_name(task)

        if normalized_task:
            if normalized_task == SCIENCEQA_TASK_CLOSED_CHOICE:
                return [INDEX_FINETUNE_STEM, INDEX_FINETUNE_EXPLAIN]
            if normalized_task in {SCIENCEQA_TASK_TRUE_FALSE, SCIENCEQA_TASK_YES_NO}:
                return [INDEX_FINETUNE_STEM, INDEX_FINETUNE_EXPLAIN]
            if cls._is_rag_task(normalized_task):
                return [INDEX_RAG, INDEX_FINETUNE_EXPLAIN]

        if normalized_intent == "generate_question_rag":
            return [INDEX_FINETUNE_STEM]

        if normalized_intent == "follow_up_with_coreference":
            if normalized_qtype in {"multiple_choice", "binary"}:
                return [INDEX_FINETUNE_STEM, INDEX_FINETUNE_EXPLAIN]
            if normalized_qtype == "reasoning_reading":
                return [INDEX_RAG, INDEX_FINETUNE_EXPLAIN]
            return [INDEX_FINETUNE_STEM, INDEX_FINETUNE_EXPLAIN, INDEX_RAG]

        if normalized_qtype == "multiple_choice":
            return [INDEX_FINETUNE_STEM]
        if normalized_qtype == "binary":
            return [INDEX_FINETUNE_STEM, INDEX_RAG, INDEX_FINETUNE_EXPLAIN]
        if normalized_qtype == "reasoning_reading":
            return [INDEX_RAG]
        return [INDEX_RAG, INDEX_FINETUNE_STEM, INDEX_FINETUNE_EXPLAIN]

    @classmethod
    def _merge_binary_task_filter(cls, metadata_filter: dict[str, Any] | None, normalized_qtype: str) -> dict[str, Any] | None:
        if normalized_qtype != "binary":
            return metadata_filter
        if metadata_filter and "task" in metadata_filter:
            return metadata_filter
        binary_task_values = [SCIENCEQA_TASK_YES_NO, SCIENCEQA_TASK_TRUE_FALSE, *cls._rag_task_aliases()]
        deduped_binary_task_values: list[str] = []
        for item in binary_task_values:
            if item not in deduped_binary_task_values:
                deduped_binary_task_values.append(item)
        binary_task_filter = {"$in": deduped_binary_task_values}
        if not metadata_filter:
            return {"task": binary_task_filter}
        merged = dict(metadata_filter)
        existing = merged.get("task")
        if isinstance(existing, str) and existing.strip():
            values = [existing, *deduped_binary_task_values]
            deduped: list[str] = []
            for item in values:
                if item not in deduped:
                    deduped.append(item)
            merged["task"] = {"$in": deduped}
        elif isinstance(existing, dict):
            if "$in" in existing and isinstance(existing["$in"], list):
                values = [str(x) for x in existing["$in"]]
                for task in (SCIENCEQA_TASK_YES_NO, SCIENCEQA_TASK_TRUE_FALSE, RAG_TASK_NAME):
                    if task not in values:
                        values.append(task)
                merged["task"] = {"$in": values}
            else:
                merged["task"] = binary_task_filter
        else:
            merged["task"] = binary_task_filter
        return merged

    @classmethod
    def _merge_reasoning_task_filter(cls, metadata_filter: dict[str, Any] | None, normalized_qtype: str) -> dict[str, Any] | None:
        if normalized_qtype != "reasoning_reading":
            return metadata_filter
        if metadata_filter and "task" in metadata_filter:
            return metadata_filter
        reasoning_task_filter = {"$in": cls._rag_task_aliases()}
        if not metadata_filter:
            return {"task": reasoning_task_filter}
        merged = dict(metadata_filter)
        merged["task"] = reasoning_task_filter
        return merged

    def _retrieve_hierarchical(
        self,
        *,
        query_variants: list[str],
        top_k: int,
        threshold: float,
        parent_filter: dict[str, Any] | None,
        index_sequence: list[str],
        question_type: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.hierarchical_indexer is None or top_k <= 0:
            return [], {"vector_query_elapsed_ms": 0.0}

        normalized_qtype = self._normalize_question_type(question_type)
        query_top_k = max(top_k, 60) if normalized_qtype == "reasoning_reading" else top_k
        merged: dict[str, dict[str, Any]] = {}
        vector_query_elapsed_ms = 0.0
        for variant in query_variants:
            rows, profile = self._query_hierarchical(
                query=variant,
                top_k=query_top_k,
                threshold=threshold,
                parent_filter=parent_filter or {},
                index_sequence=index_sequence,
            )
            vector_query_elapsed_ms += float(profile.get("vector_query_elapsed_ms", 0.0) or 0.0)
            for row in rows:
                parent_id = str(row.get("parent_id", ""))
                if not parent_id:
                    continue
                prev = merged.get(parent_id)
                if prev is None or float(prev.get("score", 0.0)) < float(row.get("score", 0.0)):
                    payload = dict(row)
                    payload["matched_query"] = variant
                    merged[parent_id] = payload

        hits = list(merged.values())
        hits = self._rerank_hits(hits=hits, query_variants=query_variants, question_type=question_type)
        return hits[:top_k], {"vector_query_elapsed_ms": round(vector_query_elapsed_ms, 3)}

    def _query_hierarchical(
        self,
        *,
        query: str,
        top_k: int,
        threshold: float,
        parent_filter: dict[str, Any],
        index_sequence: list[str],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.hierarchical_indexer is None:
            return [], {"vector_query_elapsed_ms": 0.0}

        per_index_k = max(top_k * 12, 96)
        merged_by_parent: dict[str, dict[str, Any]] = {}
        vector_query_elapsed_ms = 0.0

        for index_name in index_sequence:
            query_result = self.hierarchical_indexer.query_children_then_merge_parent(
                query_text=query,
                index_name=index_name,
                top_k=per_index_k,
                parent_filter=parent_filter,
            )
            rows = list(query_result.get("rows", []) or [])
            vector_query_elapsed_ms += float(query_result.get("vector_query_elapsed_ms", 0.0) or 0.0)
            for row in rows:
                score = float(row.get("score", 0.0))
                if score < threshold:
                    continue

                parent_id = str(row.get("parent_id", ""))
                if not parent_id:
                    continue

                parent_meta = dict(row.get("parent_metadata", {}) or {})
                child_meta = dict(row.get("chunk_metadata", {}) or {})
                if not self._is_version_consistent(child_meta, parent_meta):
                    continue

                payload = {
                    "chunk_id": str(row.get("chunk_id", "")),
                    "text": str(row.get("parent_text", "") or ""),
                    "metadata": parent_meta,
                    "score": score,
                    "distance": float(row.get("distance", 0.0)),
                    "applied_filter": parent_filter,
                    "parent_id": parent_id,
                    "parent_text": str(row.get("parent_text", "") or ""),
                    "parent_metadata": parent_meta,
                    "chunk_text": str(row.get("chunk_text", "") or ""),
                    "chunk_metadata": child_meta,
                    "index_name": str(child_meta.get("index_name", index_name)),
                }
                previous = merged_by_parent.get(parent_id)
                if previous is None or float(previous.get("score", 0.0)) < score:
                    merged_by_parent[parent_id] = payload

        hits = list(merged_by_parent.values())
        hits.sort(key=lambda item: (-float(item.get("score", 0.0)), float(item.get("distance", 0.0))))
        return hits, {"vector_query_elapsed_ms": round(vector_query_elapsed_ms, 3)}

    def _retrieve_with_profile(
        self,
        *,
        query: str,
        top_k: int = 5,
        threshold: float = 0.5,
        metadata_filter: dict[str, Any] | None = None,
        intent: str = "",
        need_type: str = "",
        question_type: str = "",
        rewritten_question: str = "",
        context_data: dict[str, Any] | None = None,
        task: str = "",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        normalized_qtype = self._normalize_question_type(question_type)
        compact_task = self._compact_task_name(task)
        normalized_task = self._normalize_task_name(compact_task)
        dynamic_filter = build_metadata_filter(
            intent=intent,
            need_type=need_type,
            user_question=query,
            rewritten_question=rewritten_question,
            context_data=context_data,
        )
        final_filter = metadata_filter or dynamic_filter or None
        if compact_task:
            final_filter = self._build_task_filter(metadata_filter=final_filter, task=compact_task)
        else:
            final_filter = self._merge_binary_task_filter(final_filter, normalized_qtype)
            final_filter = self._merge_reasoning_task_filter(final_filter, normalized_qtype)
        index_sequence = self._select_index_sequence(
            intent=intent,
            need_type=need_type,
            question_type=normalized_qtype,
            task=normalized_task,
        )
        query_variants = self._build_query_variants(query=query, question_type=normalized_qtype)

        key = self._make_cache_key(
            query="||".join(query_variants),
            top_k=top_k,
            threshold=threshold,
            intent=intent,
            need_type=need_type,
            question_type=normalized_qtype,
            task=compact_task,
            index_sequence=index_sequence,
            metadata_filter=final_filter,
        )
        cached = self._cache_get(key)
        if cached is not None:
            return cached, {"vector_query_elapsed_ms": 0.0, "cache_hit": True}

        if self.hierarchical_indexer is not None:
            result, profile = self._retrieve_hierarchical(
                query_variants=query_variants,
                top_k=top_k,
                threshold=threshold,
                parent_filter=final_filter,
                index_sequence=index_sequence,
                question_type=normalized_qtype,
            )
        else:
            legacy_started = time.perf_counter()
            result = self._retrieve_legacy(
                query=query,
                top_k=top_k,
                threshold=threshold,
                metadata_filter=final_filter,
            )
            profile = {
                "vector_query_elapsed_ms": round((time.perf_counter() - legacy_started) * 1000.0, 3),
                "cache_hit": False,
            }
            result = self._rerank_hits(hits=result, query_variants=query_variants, question_type=normalized_qtype)
            result = result[:top_k]

        self._cache_set(key, result)
        profile["cache_hit"] = bool(profile.get("cache_hit", False))
        return result, profile

    def _retrieve_legacy(
        self,
        *,
        query: str,
        top_k: int,
        threshold: float,
        metadata_filter: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if self.client is None:
            return []
        hits = self.client.query(
            query_text=query,
            top_k=top_k,
            metadata_filter=metadata_filter,
            threshold=threshold,
        )
        return [
            {
                "chunk_id": hit.chunk_id,
                "text": hit.text,
                "metadata": hit.metadata,
                "score": hit.score,
                "distance": hit.distance,
                "applied_filter": metadata_filter or {},
            }
            for hit in hits
        ]

    def retrieve_focused_by_parent_ids(
        self,
        *,
        query: str,
        parent_ids: list[str],
        top_k: int = 5,
        question_type: str = "",
    ) -> list[dict[str, Any]]:
        if self.hierarchical_indexer is None or top_k <= 0:
            return []

        normalized_qtype = self._normalize_question_type(question_type)
        query_variants = self._build_query_variants(query=query, question_type=normalized_qtype)
        query_tokens: set[str] = set()
        for variant in query_variants:
            query_tokens.update(self._tokenize_for_overlap(variant))

        cleaned_parent_ids: list[str] = []
        for parent_id in parent_ids:
            value = str(parent_id or "").strip()
            if value and value not in cleaned_parent_ids:
                cleaned_parent_ids.append(value)
        if not cleaned_parent_ids:
            return []

        raw = self.hierarchical_indexer.parent_collection.get(
            ids=cleaned_parent_ids,
            include=["documents", "metadatas"],
        )

        hits: list[dict[str, Any]] = []
        ids = raw.get("ids", []) or []
        docs = raw.get("documents", []) or []
        metas = raw.get("metadatas", []) or []
        for parent_id, doc, meta in zip(ids, docs, metas):
            text = str(doc or "")
            if not text:
                continue
            metadata = dict(meta or {})
            hit_tokens = self._tokenize_for_overlap(text)
            overlap = (len(query_tokens & hit_tokens) / len(query_tokens)) if query_tokens else 0.0
            contains_bonus = 0.0
            compact_text = " ".join(text.lower().split())
            for variant in query_variants:
                compact_variant = " ".join(str(variant or "").lower().split())
                if compact_variant and compact_variant in compact_text:
                    contains_bonus = max(contains_bonus, 0.2)
                    break

            score = min(1.0, max(0.55, overlap * 0.8 + contains_bonus + 0.2))
            hits.append(
                {
                    "chunk_id": f"{parent_id}:focused",
                    "text": text,
                    "metadata": metadata,
                    "score": score,
                    "distance": round(max(0.0, 1.0 - score), 6),
                    "applied_filter": {"parent_id": {"$in": cleaned_parent_ids}},
                    "parent_id": str(parent_id),
                    "parent_text": text,
                    "parent_metadata": metadata,
                    "chunk_text": text,
                    "index_name": "focused_parent",
                }
            )

        reranked = self._rerank_hits(
            hits=hits,
            query_variants=query_variants,
            question_type=normalized_qtype,
        )
        return reranked[:top_k]

    def retrieve_focused_with_policy(
        self,
        *,
        query: str,
        parent_ids: list[str],
        top_k: int = 5,
        question_type: str = "",
    ) -> dict[str, Any]:
        normalized_qtype = self._normalize_question_type(question_type)
        hits = self.retrieve_focused_by_parent_ids(
            query=query,
            parent_ids=parent_ids,
            top_k=top_k,
            question_type=normalized_qtype,
        )
        scores = [float(hit.get("score", 0.0)) for hit in hits]
        max_score = max(scores, default=0.0)
        second_score = sorted(scores, reverse=True)[1] if len(scores) > 1 else 0.0
        top_margin = max(0.0, max_score - second_score)
        decision = decide_retrieval_action(max_score=max_score, top_margin=top_margin)
        policy = decision.model_dump(mode="json")
        if normalized_qtype == "binary" and policy.get("action") == "fallback" and hits:
            policy["action"] = "answer"
            policy["override_reason"] = "focused_binary_hit"
        return {
            "hits": hits,
            "policy": policy,
            "cache": self.get_cache_stats(),
            "mode": "focused_parent_ids",
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.5,
        metadata_filter: dict[str, Any] | None = None,
        intent: str = "",
        need_type: str = "",
        question_type: str = "",
        rewritten_question: str = "",
        context_data: dict[str, Any] | None = None,
        task: str = "",
    ) -> list[dict[str, Any]]:
        result, _ = self._retrieve_with_profile(
            query=query,
            top_k=top_k,
            threshold=threshold,
            metadata_filter=metadata_filter,
            intent=intent,
            need_type=need_type,
            question_type=question_type,
            rewritten_question=rewritten_question,
            context_data=context_data,
            task=task,
        )
        return result

    def retrieve_with_policy(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.5,
        metadata_filter: dict[str, Any] | None = None,
        intent: str = "",
        need_type: str = "",
        question_type: str = "",
        rewritten_question: str = "",
        context_data: dict[str, Any] | None = None,
        task: str = "",
    ) -> dict[str, Any]:
        normalized_qtype = self._normalize_question_type(question_type)
        normalized_intent = (intent or "").strip().lower()
        if not normalized_intent:
            normalized_intent = {
                "need1": "solve_question_rag",
                "need2": "solve_question_rag",
                "need3": "follow_up_with_coreference",
                "need4": "generate_question_rag",
            }.get((need_type or "").strip().lower(), "other")
        hits, retrieval_profile = self._retrieve_with_profile(
            query=query,
            top_k=top_k,
            threshold=threshold,
            metadata_filter=metadata_filter,
            intent=intent,
            need_type=need_type,
            question_type=normalized_qtype,
            rewritten_question=rewritten_question,
            context_data=context_data,
            task=task,
        )
        scores = [float(hit.get("score", 0.0)) for hit in hits]
        max_score = max(scores, default=0.0)
        second_score = sorted(scores, reverse=True)[1] if len(scores) > 1 else 0.0
        top_margin = max(0.0, max_score - second_score)
        decision = decide_retrieval_action(max_score=max_score, top_margin=top_margin)
        policy = decision.model_dump(mode="json")

        if normalized_qtype == "binary" and policy.get("action") == "fallback":
            has_rag_hit = any(
                str(hit.get("metadata", {}).get("task", "")) == RAG_TASK_NAME
                for hit in hits
                if isinstance(hit, dict)
            )
            if has_rag_hit:
                policy["action"] = "answer"
                policy["override_reason"] = "binary_with_rag_hit"

        if normalized_qtype == "reasoning_reading" and hits:
            normalized_query = " ".join(str(query or "").lower().split())
            top_text = " ".join(str(hits[0].get("text", "")).lower().split())
            if (
                normalized_query
                and len(normalized_query) >= 12
                and normalized_query in top_text
                and policy.get("action") in {"fallback", "reject"}
            ):
                policy["action"] = "answer"
                policy["override_reason"] = "reasoning_exact_question_hit"

        if normalized_intent == "generate_question_rag" and hits:
            if policy.get("action") in {"fallback", "reject"}:
                policy["action"] = "answer"
                policy["override_reason"] = "generate_with_metadata_hits"

        return {
            "hits": hits,
            "policy": policy,
            "cache": self.get_cache_stats(),
            "retrieval_profile": retrieval_profile,
        }
