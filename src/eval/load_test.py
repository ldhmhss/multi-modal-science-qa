from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from src.config import get_settings
from src.graph import GraphNodes, GraphRunner
from src.inference import LocalModelClient
from src.mcp_tools import ModelInferenceService

Mode = Literal["http", "local"]

DEFAULT_QUESTIONS = [
    "这些州中哪一个最靠北？A.西弗吉尼亚州 B.路易斯安那州 C.亚利桑那州 D.俄克拉荷马州",
    "为什么上一题答案是A？我不理解解析。",
    "上一道题的解析为什么和这道题不一样？",
    "请按二年级地理主题出3道练习题。",
]


@dataclass(slots=True)
class RequestRecord:
    ok: bool
    latency_ms: float
    status_code: int
    error: str = ""


def _load_questions(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return DEFAULT_QUESTIONS
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines or DEFAULT_QUESTIONS


def summarize(records: list[RequestRecord], elapsed_seconds: float) -> dict[str, Any]:
    total = len(records)
    ok_count = sum(1 for row in records if row.ok)
    err_count = total - ok_count
    lat = [row.latency_ms for row in records]

    if lat:
        s = sorted(lat)
        p50 = s[int(0.50 * (len(s) - 1))]
        p95 = s[int(0.95 * (len(s) - 1))]
        p99 = s[int(0.99 * (len(s) - 1))]
        avg = statistics.mean(s)
        max_v = max(s)
    else:
        p50 = p95 = p99 = avg = max_v = 0.0

    achieved_qps = (total / elapsed_seconds) if elapsed_seconds > 0 else 0.0
    success_rate = (ok_count / total) if total else 0.0

    return {
        "total_requests": total,
        "ok_requests": ok_count,
        "error_requests": err_count,
        "success_rate": round(success_rate, 6),
        "achieved_qps": round(achieved_qps, 3),
        "latency_ms": {
            "avg": round(avg, 3),
            "p50": round(p50, 3),
            "p95": round(p95, 3),
            "p99": round(p99, 3),
            "max": round(max_v, 3),
        },
    }


async def _run_http(
    *,
    url: str,
    timeout: float,
    qps: int,
    duration_seconds: int,
    concurrency: int,
    questions: list[str],
) -> list[RequestRecord]:
    interval = 1.0 / max(1, qps)
    total_requests = max(1, int(qps * duration_seconds))
    sem = asyncio.Semaphore(max(1, concurrency))
    records: list[RequestRecord] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        async def fire(index: int) -> None:
            question = questions[index % len(questions)]
            payload = {
                "session_id": f"load-{index % 32}",
                "user_question": question,
            }
            async with sem:
                start = time.perf_counter()
                try:
                    resp = await client.post(url, json=payload)
                    body = {}
                    try:
                        body = resp.json()
                    except Exception:  # noqa: BLE001
                        body = {}
                    ok = resp.status_code == 200 and int(body.get("code", -1)) == 0
                    records.append(
                        RequestRecord(
                            ok=ok,
                            latency_ms=(time.perf_counter() - start) * 1000,
                            status_code=resp.status_code,
                            error="" if ok else body.get("message", "http_failed"),
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    records.append(
                        RequestRecord(
                            ok=False,
                            latency_ms=(time.perf_counter() - start) * 1000,
                            status_code=0,
                            error=str(exc),
                        )
                    )

        tasks = []
        next_at = time.perf_counter()
        for idx in range(total_requests):
            now = time.perf_counter()
            if now < next_at:
                await asyncio.sleep(next_at - now)
            tasks.append(asyncio.create_task(fire(idx)))
            next_at += interval
        await asyncio.gather(*tasks)
    return records


async def _run_local(
    *,
    qps: int,
    duration_seconds: int,
    concurrency: int,
    questions: list[str],
    use_real_model: bool,
) -> list[RequestRecord]:
    interval = 1.0 / max(1, qps)
    total_requests = max(1, int(qps * duration_seconds))
    sem = asyncio.Semaphore(max(1, concurrency))
    records: list[RequestRecord] = []
    mode = "auto" if use_real_model else "stub"
    nodes = GraphNodes(model_service=ModelInferenceService(client=LocalModelClient(mode=mode)))
    runner = GraphRunner(nodes=nodes)

    async def fire(index: int) -> None:
        question = questions[index % len(questions)]
        session_id = f"local-{index % 32}"
        async with sem:
            start = time.perf_counter()
            try:
                result = await asyncio.to_thread(
                    runner.run_turn,
                    session_id=session_id,
                    user_question=question,
                )
                ok = str(result.get("status", "")) == "completed"
                records.append(
                    RequestRecord(
                        ok=ok,
                        latency_ms=(time.perf_counter() - start) * 1000,
                        status_code=200 if ok else 500,
                        error="" if ok else str(result.get("error", "graph_failed")),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                records.append(
                    RequestRecord(
                        ok=False,
                        latency_ms=(time.perf_counter() - start) * 1000,
                        status_code=0,
                        error=str(exc),
                    )
                )

    tasks = []
    next_at = time.perf_counter()
    for idx in range(total_requests):
        now = time.perf_counter()
        if now < next_at:
            await asyncio.sleep(next_at - now)
        tasks.append(asyncio.create_task(fire(idx)))
        next_at += interval
    await asyncio.gather(*tasks)
    return records


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Load test for chat turn API / local graph runner.")
    parser.add_argument("--mode", choices=["http", "local"], default="local")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000/chat/turn")
    parser.add_argument("--qps", type=int, default=settings.load_test_default_qps)
    parser.add_argument("--duration-seconds", type=int, default=settings.load_test_default_duration_seconds)
    parser.add_argument("--concurrency", type=int, default=settings.load_test_default_concurrency)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--questions-file", type=Path, default=None)
    parser.add_argument("--local-use-real-model", action="store_true")
    parser.add_argument("--output", type=Path, default=settings.log_dir / "load_test.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = _load_questions(args.questions_file)
    started = time.perf_counter()

    if args.mode == "http":
        records = asyncio.run(
            _run_http(
                url=args.url,
                timeout=args.timeout,
                qps=args.qps,
                duration_seconds=args.duration_seconds,
                concurrency=args.concurrency,
                questions=questions,
            )
        )
    else:
        records = asyncio.run(
            _run_local(
                qps=args.qps,
                duration_seconds=args.duration_seconds,
                concurrency=args.concurrency,
                questions=questions,
                use_real_model=args.local_use_real_model,
            )
        )

    elapsed = time.perf_counter() - started
    summary = summarize(records, elapsed_seconds=elapsed)
    payload = {
        "meta": {
            "timestamp": int(time.time() * 1000),
            "mode": args.mode,
            "qps_target": args.qps,
            "duration_seconds": args.duration_seconds,
            "concurrency": args.concurrency,
            "elapsed_seconds": round(elapsed, 3),
        },
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
