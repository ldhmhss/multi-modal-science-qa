# Docker Deployment Guide

This document focuses on container deployment. For local development, API examples, and evaluation usage, see `USAGE.md`.

## Architecture

The Docker Compose setup now splits workloads:

- `rag-api` (stateless): LangGraph orchestration, routing, rewrite, retrieval policy, inference.
- `vector-store` (stateful): Chroma server with persistent volume for embeddings/index.

This matches production-style separation and is ready to migrate to Kubernetes.

## Quick Start

```powershell
cd C:\Users\mhss\Desktop\agent\agent_new
Copy-Item .env.example .env -ErrorAction SilentlyContinue
docker compose up -d --build
```

## Check status

```powershell
docker compose ps
docker compose logs -f rag-api
docker compose logs -f vector-store
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

## Persistence

- Chroma index data: `./.chroma -> /chroma/chroma` (in `vector-store`)
- App logs: `./logs -> /app/logs` (in `rag-api`)

## Environment mode switch

Use these envs to decide Chroma connection mode:

- local: `CHROMA_CLIENT_MODE=local` + `CHROMA_PERSIST_DIR=.chroma`
- remote server: `CHROMA_CLIENT_MODE=http`, `CHROMA_HTTP_HOST`, `CHROMA_HTTP_PORT`

Compose defaults to `http` mode with `vector-store` service discovery.

## Build index manually

```powershell
docker compose exec rag-api python -m src.ingest.hierarchical_index_builder --verify-only --verify-limit 2000
```

## Stop

```powershell
docker compose stop
docker compose down
```
