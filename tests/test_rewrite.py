from __future__ import annotations

from src.rewrite import rewrite_question
from src.schemas import ContextTurnRecord


def _history() -> list[ContextTurnRecord]:
    return [
        ContextTurnRecord(
            session_id="s1",
            round_num=1,
            timestamp_ms=1,
            user_question="上一道西瓜题：西瓜属于水果还是蔬菜？",
            system_response="西瓜属于水果。",
            question="西瓜属于水果还是蔬菜？",
            solution="西瓜是典型水果。",
            answer="水果",
        ),
        ContextTurnRecord(
            session_id="s1",
            round_num=2,
            timestamp_ms=2,
            user_question="地球自转方向是什么？",
            system_response="由西向东。",
            question="地球自转方向是什么？",
            solution="地球自转方向是由西向东。",
            answer="由西向东",
        ),
    ]


def test_need3_mixed_reference_rewrite() -> None:
    result = rewrite_question(
        need_type="need3",
        user_question="上一道西瓜题的解析为什么和这道题不一样？",
        history=_history(),
    )
    assert result.success is True
    assert result.requires_clarification is False
    assert "题干" in result.rewritten_question
    assert "这道题" not in result.rewritten_question


def test_need3_unresolved_reference_requires_clarification() -> None:
    result = rewrite_question(
        need_type="need3",
        user_question="上一道菠萝题的解析为什么不一样？",
        history=_history(),
    )
    assert result.success is False
    assert result.requires_clarification is True
    assert "关键词" in result.clarification_prompt


def test_need1_incomplete_requires_clarification_without_history() -> None:
    result = rewrite_question(
        need_type="need1",
        user_question="答案？",
        history=[],
    )
    assert result.success is False
    assert result.requires_clarification is True
