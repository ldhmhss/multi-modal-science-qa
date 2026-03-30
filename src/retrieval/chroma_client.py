from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

from chromadb.api.models.Collection import Collection

from src.config import get_settings
from src.retrieval.chroma_connection import create_chroma_client, normalize_chroma_mode

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(slots=True)
class SearchResult:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    distance: float


class HashEmbedding:
    """Dependency-free embedding function for local indexing and retrieval."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = TOKEN_PATTERN.findall((text or "").lower())
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + (digest[5] / 255.0) * 0.2
            vec[idx] += sign * weight

        norm = math.sqrt(sum(value * value for value in vec))
        if norm == 0.0:
            return vec
        return [value / norm for value in vec]


class ChromaVectorClient:
    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        embedding_dimension: int = 384,
    ) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or str(settings.chroma_persist_dir)
        self.collection_name = collection_name or settings.chroma_collection_main
        self.embedder = HashEmbedding(dimension=embedding_dimension)
        self.client_mode = normalize_chroma_mode(settings.chroma_client_mode)
        self._client = create_chroma_client(
            settings=settings,
            persist_dir_override=self.persist_dir if self.client_mode == "local" else None,
        )
        self._collection: Collection | None = None

    def _refresh_collection(self) -> Collection:
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        return self._collection

    @staticmethod
    def _is_missing_collection_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return "collection" in message and "does not exist" in message

    def _run_with_collection_retry(self, fn):
        try:
            return fn()
        except Exception as exc:
            if not self._is_missing_collection_error(exc):
                raise
            self._refresh_collection()
            return fn()

    @property
    def collection(self) -> Collection:
        if self._collection is None:
            self._refresh_collection()
        return self._collection

    def reset_collection(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(name=self.collection_name)

    def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        embeddings = self.embedder.embed_texts(texts)
        self._run_with_collection_retry(
            lambda: self.collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        )

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        threshold: float = 0.5,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []

        query_embedding = self.embedder.embed_one(query_text)
        result = self._run_with_collection_retry(
            lambda: self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=self._normalize_where(metadata_filter),
                include=["documents", "metadatas", "distances"],
            )
        )

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        hits: list[SearchResult] = []
        for chunk_id, doc, meta, distance in zip(ids, docs, metas, distances):
            # For cosine distance in Chroma, lower is better. Convert to similarity-like score.
            score = max(0.0, min(1.0, 1.0 - (float(distance) / 2.0)))
            if score < threshold:
                continue
            hits.append(
                SearchResult(
                    chunk_id=str(chunk_id),
                    text=str(doc or ""),
                    metadata=dict(meta or {}),
                    score=score,
                    distance=float(distance),
                )
            )
        return hits

    def delete(self, ids: list[str] | None = None, metadata_filter: dict[str, Any] | None = None) -> None:
        if ids:
            self._run_with_collection_retry(lambda: self.collection.delete(ids=ids))
            return
        if metadata_filter:
            self._run_with_collection_retry(
                lambda: self.collection.delete(where=self._normalize_where(metadata_filter))
            )

    def get(
        self,
        ids: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        include = ["documents", "metadatas"]
        result = self._run_with_collection_retry(
            lambda: self.collection.get(
                ids=ids,
                where=self._normalize_where(metadata_filter),
                include=include,
                limit=limit,
            )
        )
        out: list[dict[str, Any]] = []
        for chunk_id, doc, meta in zip(
            result.get("ids", []),
            result.get("documents", []),
            result.get("metadatas", []),
        ):
            out.append(
                {
                    "chunk_id": str(chunk_id),
                    "text": str(doc or ""),
                    "metadata": dict(meta or {}),
                }
            )
        return out

    def count(self) -> int:
        return int(self._run_with_collection_retry(lambda: self.collection.count()))

    def backend_ready(self) -> bool:
        heartbeat = getattr(self._client, "heartbeat", None)
        try:
            if callable(heartbeat):
                heartbeat()
                return True
            _ = self.count()
            return True
        except Exception:
            return False

    @staticmethod
    def _normalize_where(metadata_filter: dict[str, Any] | None) -> dict[str, Any] | None:
        if not metadata_filter:
            return None
        items = list(metadata_filter.items())
        if len(items) <= 1:
            return dict(items)
        return {"$and": [{key: value} for key, value in items]}
