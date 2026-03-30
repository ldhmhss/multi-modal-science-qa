from __future__ import annotations

import json
from typing import Any

import chromadb

from src.config import Settings, get_settings


def normalize_chroma_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    if value in {"http", "remote", "server"}:
        return "http"
    return "local"


def _parse_headers_json(raw: str) -> dict[str, str] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        return None
    headers: dict[str, str] = {}
    for key, value in loaded.items():
        k = str(key or "").strip()
        if not k:
            continue
        headers[k] = str(value or "")
    return headers or None


def create_chroma_client(
    *,
    settings: Settings | None = None,
    persist_dir_override: str | None = None,
) -> Any:
    cfg = settings or get_settings()
    mode = normalize_chroma_mode(cfg.chroma_client_mode)
    if mode == "http":
        kwargs: dict[str, Any] = {
            "host": cfg.chroma_http_host,
            "port": int(cfg.chroma_http_port),
            "ssl": bool(cfg.chroma_http_ssl),
            "tenant": cfg.chroma_http_tenant,
            "database": cfg.chroma_http_database,
        }
        headers = _parse_headers_json(cfg.chroma_http_headers_json)
        if headers:
            kwargs["headers"] = headers
        try:
            return chromadb.HttpClient(**kwargs)
        except TypeError:
            kwargs.pop("tenant", None)
            kwargs.pop("database", None)
            return chromadb.HttpClient(**kwargs)
    persist_dir = persist_dir_override or str(cfg.chroma_persist_dir)
    return chromadb.PersistentClient(path=persist_dir)

