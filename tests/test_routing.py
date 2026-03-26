from __future__ import annotations

from src.routing import RouteDecisionEngine
from src.schemas import RouteRequest


def test_route_need4_generation_with_metadata() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(user_question="请按二年级地理主题出题，来3道练习题")
    result = engine.route(request)
    assert result.fallback_needed is False
    assert result.need_type == "need4"
    assert result.question_type == "other"
    assert result.metadata_hints.get("grade") == "grade2"
    assert result.metadata_hints.get("subject") == "social science"


def test_route_need2_followup_requires_history() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question="为什么这个答案是A，我不理解",
        last_assistant_answer="上一题答案是A，因为罗盘指向北。",
    )
    result = engine.route(request)
    assert result.fallback_needed is False
    assert result.need_type == "need3"
    assert result.requires_context is True


def test_route_need3_coreference_triggers_rewrite() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question="上一道题的解析为什么和这道题不一样？",
        last_user_question="这些州中哪一个最靠北？",
        last_assistant_answer="答案是西弗吉尼亚州。",
    )
    result = engine.route(request)
    assert result.fallback_needed is False
    assert result.need_type == "need3"
    assert result.needs_rewrite is True
    assert result.requires_context is True


def test_route_need1_direct_question() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question="这些州中哪一个最靠北？A.西弗吉尼亚州 B.路易斯安那州 C.亚利桑那州 D.俄克拉荷马州"
    )
    result = engine.route(request)
    assert result.need_type == "need1"
    assert result.question_type == "multiple_choice"


def test_route_binary_question_unified_type() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question="True or False: The square root of 16 is 4."
    )
    result = engine.route(request)
    assert result.need_type == "need1"
    assert result.question_type == "binary"


def test_route_binary_interrogative_type() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(user_question="Does the Earth orbit the Sun?")
    result = engine.route(request)
    assert result.need_type == "need1"
    assert result.question_type == "binary"


def test_route_fuzzy_without_history_for_coreference() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(user_question="这道题再解释一下")
    result = engine.route(request)
    assert result.fallback_needed is True
    assert result.fallback_scene == "route_fuzzy"


def test_route_mc_standalone_not_misclassified_as_coreference() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question=(
            "Identify the question that Kathleen and Bryant's experiment can best answer. "
            "0. Does Kathleen's snowboard slide down a hill in less time when it has a layer of wax "
            "or when it does not have a layer of wax? "
            "1. Does Kathleen's snowboard slide down a hill in less time when it has a thin layer of wax "
            "or a thick layer of wax?"
        ),
        last_user_question="上一题是什么来着？",
        last_assistant_answer="上一题是地理题。",
    )
    result = engine.route(request)
    assert result.need_type == "need1"
    assert result.intent == "solve_question_rag"
    assert result.question_type == "multiple_choice"


def test_route_previous_answer_followup_keeps_need3() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question="上一题答案是many election campaigns吗",
        last_user_question="social media has become a popular medium for what ?",
        last_assistant_answer="many election campaigns",
    )
    result = engine.route(request)
    assert result.need_type == "need3"
    assert result.intent == "follow_up_with_coreference"
    assert result.needs_rewrite is True


def test_route_need4_generation_with_english_metadata_hints() -> None:
    engine = RouteDecisionEngine()
    request = RouteRequest(
        user_question=(
            "出一道grade: grade2\n"
            "subject: social science\n"
            "topic: geography\n"
            "category: Geography的题目"
        )
    )
    result = engine.route(request)
    assert result.need_type == "need4"
    assert result.metadata_hints.get("grade") == "grade2"
    assert result.metadata_hints.get("subject") == "social science"
    assert result.metadata_hints.get("topic") == "geography"
