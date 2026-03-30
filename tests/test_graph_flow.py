from __future__ import annotations

import tempfile
from pathlib import Path

import httpx

from src.config import get_settings
from src.context import ContextStore
from src.graph import GraphNodes, GraphRunner
from src.inference import LocalModelClient
from src.mcp_tools import ModelInferenceService
from src.retrieval import ChromaVectorClient


class _StubRetriever:
    def __init__(self, action: str) -> None:
        self.action = action
        self.last_query = ""

    def retrieve_with_policy(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.last_query = str(kwargs.get("query", ""))
        return {
            "hits": [
                {"chunk_id": "x1", "text": "sample question block", "score": 0.72, "metadata": {}},
                {"chunk_id": "x2", "text": "sample explanation block", "score": 0.68, "metadata": {}},
            ],
            "policy": {
                "action": self.action,
                "max_score": 0.72,
                "fuzzy_low": 0.5,
                "fuzzy_high": 0.8,
                "reject_text": "reject",
            },
        }

    def retrieve_focused_with_policy(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.last_query = str(kwargs.get("query", ""))
        return {
            "mode": "focused_parent_ids",
            "hits": [
                {"chunk_id": "x1", "text": "sample question block", "score": 0.72, "metadata": {}, "parent_id": "p1"}
            ],
            "policy": {
                "action": self.action,
                "max_score": 0.72,
                "fuzzy_low": 0.5,
                "fuzzy_high": 0.8,
                "reject_text": "reject",
            },
        }


class _FailingModelClient:
    def __init__(self) -> None:
        self.model_path = get_settings().model_path

    def generate(self, *args, **kwargs):  # noqa: ANN002, ANN003
        request = httpx.Request("POST", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        response = httpx.Response(403, request=request)
        raise httpx.HTTPStatusError("403 Forbidden", request=request, response=response)


def _make_runner_with_stub_retriever(action: str) -> GraphRunner:
    temp_dir = Path(tempfile.mkdtemp())
    context_client = ChromaVectorClient(
        persist_dir=str(temp_dir / "chroma"),
        collection_name="graph_ctx_test",
    )
    context_client.reset_collection()
    nodes = GraphNodes(
        context_store=ContextStore(client=context_client),
        retriever=_StubRetriever(action=action),  # type: ignore[arg-type]
        model_service=ModelInferenceService(client=LocalModelClient(mode="stub")),
    )
    return GraphRunner(nodes=nodes)


def _assert_latency_fields(result: dict[str, object]) -> None:
    timing = result.get("timing")
    assert isinstance(timing, dict)
    milestones = timing.get("milestones_ms")
    assert isinstance(milestones, dict)
    assert milestones.get("time_to_route_ms") is not None
    assert milestones.get("time_to_final_response_ms") is not None
    assert milestones.get("total_turn_elapsed_ms") is not None


def test_graph_flow_answer_path() -> None:
    runner = _make_runner_with_stub_retriever(action="answer")
    result = runner.run_turn(
        session_id="s-graph-1",
        user_question="Which state is farthest north? A. West Virginia B. Louisiana",
    )
    assert result["status"] == "completed"
    assert "Inference" in result.get("trace", [])
    assert result.get("final_response", "")
    _assert_latency_fields(result)


def test_graph_flow_retrieval_fallback_path() -> None:
    runner = _make_runner_with_stub_retriever(action="fallback")
    result = runner.run_turn(
        session_id="s-graph-2",
        user_question="Which state is farthest north? A. West Virginia B. Louisiana",
    )
    retrieval = result.get("retrieval", {})
    assert result["status"] == "completed"
    assert isinstance(retrieval, dict)
    assert retrieval.get("policy", {}).get("action") == "answer"
    assert retrieval.get("policy", {}).get("override_reason") == "objective_question_direct_inference"
    assert "Inference" in result.get("trace", [])
    assert "AgentFallback" not in result.get("trace", [])
    _assert_latency_fields(result)


def test_graph_flow_reject_path() -> None:
    runner = _make_runner_with_stub_retriever(action="reject")
    result = runner.run_turn(
        session_id="s-graph-3",
        user_question="Which state is farthest north? A. West Virginia B. Louisiana",
    )
    retrieval = result.get("retrieval", {})
    assert result["status"] == "completed"
    assert isinstance(retrieval, dict)
    assert retrieval.get("policy", {}).get("action") == "answer"
    assert retrieval.get("policy", {}).get("override_reason") == "objective_question_direct_inference"
    assert "Inference" in result.get("trace", [])
    assert "Reject" not in result.get("trace", [])
    assert result.get("final_response", "")
    _assert_latency_fields(result)


def test_graph_flow_inference_http_error_falls_back_to_retrieval_answer() -> None:
    temp_dir = Path(tempfile.mkdtemp())
    context_client = ChromaVectorClient(
        persist_dir=str(temp_dir / "chroma"),
        collection_name="graph_ctx_test_http_error",
    )
    context_client.reset_collection()
    nodes = GraphNodes(
        context_store=ContextStore(client=context_client),
        retriever=_StubRetriever(action="answer"),  # type: ignore[arg-type]
        model_service=ModelInferenceService(client=_FailingModelClient()),  # type: ignore[arg-type]
    )
    runner = GraphRunner(nodes=nodes)

    result = runner.run_turn(
        session_id="s-graph-http-fallback",
        user_question="Which of these states is farthest north? A. West Virginia B. Louisiana",
    )

    inference = result.get("inference", {})
    assert result["status"] == "completed"
    assert "Exception" not in result.get("trace", [])
    assert isinstance(inference, dict)
    assert inference.get("code") == 200
    assert inference.get("degraded") is True
    assert "检索兜底" in str(inference.get("message", ""))
    assert "sample question block" in str(result.get("final_response", ""))
    _assert_latency_fields(result)


def test_followup_retrieval_prefers_anchor_question_for_focused_query() -> None:
    retriever = _StubRetriever(action="answer")
    nodes = GraphNodes(
        retriever=retriever,  # type: ignore[arg-type]
        model_service=ModelInferenceService(client=LocalModelClient(mode="stub")),
    )

    state = {
        "intent": "follow_up_with_coreference",
        "need_type": "need3",
        "question_type": "binary",
        "user_question": "上上题的答案是什么",
        "rewritten_question": "What is the answer to the question from two turns ago: 'Which of these states is farthest north? A. West Virginia B. Louisiana C. Arizona D. Oklahoma'?",
        "rewrite_result": {"referenced_rounds": [1]},
        "history": [
            {
                "round_num": 1,
                "user_question": "Which of these states is farthest north? A. West Virginia B. Louisiana C. Arizona D. Oklahoma",
                "question": "Which of these states is farthest north? A. West Virginia B. Louisiana C. Arizona D. Oklahoma",
                "system_response": "West Virginia",
                "question_type": "multiple_choice",
                "need_type": "solve_question_rag",
                "metadata": {"retrieval_parent_ids": ["finetune:dataset1-1"]},
            }
        ],
    }

    out = nodes.retrieval(state)  # type: ignore[arg-type]
    retrieval = out.get("retrieval", {})
    assert isinstance(retrieval, dict)
    assert retrieval.get("mode") == "focused_parent_ids"
    assert str(retrieval.get("query_used", "")).startswith("Which of these states is farthest north?")
    assert "What is the answer to the question from two turns ago" not in str(retriever.last_query)
