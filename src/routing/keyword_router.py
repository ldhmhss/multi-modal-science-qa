from __future__ import annotations

import re
from dataclasses import dataclass

from src.schemas import RouteRequest

NEED4_KEYWORDS = [
    "出题",
    "找题",
    "练习题",
    "来一道题",
    "给我几道",
    "生成题目",
]
NEED2_KEYWORDS = [
    "为什么",
    "不理解",
    "解释一下",
    "详细解释",
    "依据是什么",
    "怎么得出",
    "哪里错了",
]
NEED3_KEYWORDS = [
    "这题",
    "这道题",
    "上一题",
    "上一道",
    "前一道",
    "刚才那题",
    "它",
    "这个答案",
    "这个解析",
    "那道题",
]

GRADE_PATTERN = re.compile(r"([一二三四五六七八九]|[1-9])年级")
SUBJECT_WORDS = [
    "数学",
    "物理",
    "化学",
    "生物",
    "地理",
    "历史",
    "社会科学",
    "语文",
    "英语",
    "科学",
]
TOPIC_WORDS = [
    "地理",
    "力学",
    "电学",
    "太阳系",
    "植物",
    "动物",
    "实验",
    "地图",
]


@dataclass(slots=True)
class KeywordRouteResult:
    scores: dict[str, float]
    reason: str
    metadata_hints: dict[str, str]


def _count_hits(text: str, keywords: list[str]) -> int:
    return sum(1 for keyword in keywords if keyword in text)


def extract_metadata_hints(text: str) -> dict[str, str]:
    hints: dict[str, str] = {}
    grade_match = GRADE_PATTERN.search(text)
    if grade_match:
        hints["grade"] = grade_match.group(0)
    for subject in SUBJECT_WORDS:
        if subject in text:
            hints["subject"] = subject
            break
    for topic in TOPIC_WORDS:
        if topic in text:
            hints["topic"] = topic
            break
    return hints


def route_by_keywords(request: RouteRequest) -> KeywordRouteResult:
    text = (request.user_question or "").strip().lower()
    has_history = bool(request.last_user_question or request.last_assistant_answer or request.recent_rounds)

    scores = {
        "need1": 0.10,
        "need2": 0.08 if has_history else 0.03,
        "need3": 0.08 if has_history else 0.03,
        "need4": 0.03,
    }
    reasons: list[str] = []

    need4_hits = _count_hits(text, NEED4_KEYWORDS)
    if need4_hits > 0:
        scores["need4"] += min(0.85, 0.30 * need4_hits)
        reasons.append("detected_need4_keywords")

    need2_hits = _count_hits(text, NEED2_KEYWORDS)
    if need2_hits > 0 and has_history:
        scores["need2"] += min(0.85, 0.32 * need2_hits)
        reasons.append("detected_need2_keywords_with_history")
    elif need2_hits > 0:
        scores["need2"] += min(0.40, 0.15 * need2_hits)
        reasons.append("detected_need2_keywords")

    need3_hits = _count_hits(text, NEED3_KEYWORDS)
    if need3_hits > 0 and has_history:
        scores["need3"] += min(0.90, 0.35 * need3_hits)
        reasons.append("detected_coreference_keywords_with_history")
    elif need3_hits > 0:
        scores["need3"] += min(0.40, 0.15 * need3_hits)
        reasons.append("detected_coreference_keywords_without_history")

    # complete-question prior for need1
    if ("?" in text or "？" in text) and len(text) >= 10:
        scores["need1"] += 0.28
        reasons.append("looks_like_complete_question")
    if any(marker in text for marker in ["a.", "b.", "c.", "选项", "哪一个", "which"]):
        scores["need1"] += 0.22
        reasons.append("detected_choice_question_pattern")

    metadata_hints = extract_metadata_hints(text)
    if metadata_hints and scores["need4"] >= 0.2:
        scores["need4"] += 0.12
        reasons.append("detected_generation_metadata_constraints")

    return KeywordRouteResult(
        scores=scores,
        reason=";".join(reasons) if reasons else "default_keyword_routing",
        metadata_hints=metadata_hints,
    )
