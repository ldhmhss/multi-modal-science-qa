from __future__ import annotations

import time

from src.context import ContextStore
from src.mcp_tools import ContextOperationService, mcp_context_operation
from src.retrieval import ChromaVectorClient
from src.schemas import ContextTurnRecord


def _build_store(tmp_path) -> ContextStore:
    client = ChromaVectorClient(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="context_test",
    )
    client.reset_collection()
    return ContextStore(client=client)


def test_context_save_and_precise_get(tmp_path) -> None:
    store = _build_store(tmp_path)
    now_ms = int(time.time() * 1000)
    record = ContextTurnRecord(
        session_id="s1",
        round_num=1,
        timestamp_ms=now_ms,
        user_question="这些州中哪一个最靠北？",
        system_response="答案是西弗吉尼亚州。",
        need_type="need1",
        question_type="choice",
    )
    store.save_turn(record)
    got = store.get_turn("s1", 1)
    assert got is not None
    assert got.user_question == record.user_question
    assert got.need_type == "need1"


def test_context_semantic_get(tmp_path) -> None:
    store = _build_store(tmp_path)
    now_ms = int(time.time() * 1000)
    store.save_turn(
        ContextTurnRecord(
            session_id="s2",
            round_num=1,
            timestamp_ms=now_ms,
            user_question="木星体积和火星相比如何？",
            system_response="木星体积更大。",
            answer="木星",
            solution="木星体积远大于火星。",
        )
    )
    hits = store.semantic_get("s2", query_text="木星体积", top_k=3, threshold=0.0)
    assert len(hits) >= 1
    assert "record" in hits[0]
    assert "score" in hits[0]


def test_mcp_context_operation_save_get_clean(tmp_path) -> None:
    store = _build_store(tmp_path)
    service = ContextOperationService(store=store)
    payload = {
        "operation_type": "save",
        "session_id": "s3",
        "context_data": {
            "session_id": "s3",
            "round_num": 1,
            "timestamp_ms": int(time.time() * 1000),
            "user_question": "为什么是这个答案？",
            "system_response": "因为罗盘玫瑰指向北。",
        },
    }
    save_resp = mcp_context_operation(payload, service=service)
    assert save_resp["code"] == 200

    get_resp = mcp_context_operation(
        {"operation_type": "get", "session_id": "s3", "round_num": 1},
        service=service,
    )
    assert get_resp["code"] == 200
    assert get_resp["data"]["record"]["user_question"] == "为什么是这个答案？"

    clean_resp = mcp_context_operation(
        {"operation_type": "clean", "session_id": "s3"},
        service=service,
    )
    assert clean_resp["code"] == 200
