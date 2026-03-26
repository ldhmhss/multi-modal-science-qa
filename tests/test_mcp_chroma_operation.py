from __future__ import annotations

from src.mcp_tools import mcp_chroma_operation
from src.retrieval import ChromaVectorClient


def test_mcp_chroma_operation_insert_search_delete(tmp_path) -> None:
    client = ChromaVectorClient(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="mcp_chroma_test",
    )
    client.reset_collection()

    insert_payload = {
        "operation_type": "insert",
        "data": [
            {
                "chunk_id": "c1",
                "text": "west virginia is the most north among the options",
                "metadata": {"grade": "二年级", "subject": "地理"},
            },
            {
                "chunk_id": "c2",
                "text": "jupiter volume is much larger than mars",
                "metadata": {"task": "true-or false"},
            },
        ],
    }
    insert_resp = mcp_chroma_operation(insert_payload, client=client)
    assert insert_resp["code"] == 200
    assert insert_resp["data"]["count"] == 2

    search_resp = mcp_chroma_operation(
        {
            "operation_type": "search",
            "query": "which state is most north",
            "top_k": 2,
            "threshold": 0.0,
            "metadata_filter": {"grade": "二年级"},
        },
        client=client,
    )
    assert search_resp["code"] == 200
    assert len(search_resp["data"]) >= 1
    assert search_resp["data"][0]["metadata"]["grade"] == "二年级"

    delete_resp = mcp_chroma_operation(
        {
            "operation_type": "delete",
            "data": [{"chunk_id": "c1"}],
        },
        client=client,
    )
    assert delete_resp["code"] == 200
