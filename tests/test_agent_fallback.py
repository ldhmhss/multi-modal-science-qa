from __future__ import annotations

from src.agent_fallback import AgentFallbackEngine, STANDARD_REJECT_TEXT, decide_retrieval_action
from src.mcp_tools import mcp_agent_fallback


def test_decide_retrieval_action_thresholds() -> None:
    low = decide_retrieval_action(max_score=0.2, fuzzy_low=0.5, fuzzy_high=0.8)
    mid = decide_retrieval_action(max_score=0.7, fuzzy_low=0.5, fuzzy_high=0.8)
    high = decide_retrieval_action(max_score=0.9, fuzzy_low=0.5, fuzzy_high=0.8)
    assert low.action == "reject"
    assert low.reject_text == STANDARD_REJECT_TEXT
    assert mid.action == "fallback"
    assert high.action == "answer"


def test_agent_fallback_engine_retrieval_fuzzy_candidates() -> None:
    engine = AgentFallbackEngine()
    text = engine.generate(
        scene="retrieval_fuzzy",
        user_question="这题怎么做",
        context={"candidates": [{"question": "题目A"}, {"question": "题目B"}]},
    )
    assert "相似题" in text
    assert "1. 题目A" in text


def test_mcp_agent_fallback_route_fuzzy() -> None:
    response = mcp_agent_fallback(
        {
            "scene": "route_fuzzy",
            "user_question": "解释这个",
            "context": {},
        }
    )
    assert response["code"] == 200
    assert "需求类型" in (response.get("fallback_content") or "")
