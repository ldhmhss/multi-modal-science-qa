from __future__ import annotations

import re

from src.schemas import QuestionType, RouteRequest


CHOICE_MARKER_PATTERN = re.compile(r"(?<![a-z0-9])(?:[a-h]|[0-9]+)\s*[\.\)]\s*", flags=re.IGNORECASE)


def infer_question_type(request: RouteRequest, intent: str = "") -> QuestionType:
    text = (request.user_question or "").strip()
    lowered = text.lower()
    comma_count = text.count(",") + text.count("，")

    if intent == "generate_question_rag":
        return "other"
    if re.search(r"(0\.\s*(no|yes|否|是)\s*1\.\s*(yes|no|是|否)|1\.\s*(no|yes|否|是)\s*0\.\s*(yes|no|是|否))", lowered):
        return "binary"
    if re.search(r"(0\.\s*(true|false)\s*1\.\s*(false|true)|1\.\s*(true|false)\s*0\.\s*(false|true))", lowered):
        return "binary"
    if (
        ("which of these" in lowered or "which one" in lowered or "下列" in text or "哪一项" in text)
        and ("?" in text or "？" in text)
        and comma_count >= 2
    ):
        return "multiple_choice"
    if len(CHOICE_MARKER_PATTERN.findall(text)) >= 2:
        return "multiple_choice"
    if re.search(r"(a[\.\)]\s*.+b[\.\)]\s*.+c[\.\)]\s*.+d[\.\)]|choices?:|options?:|选项|哪一项)", lowered):
        return "multiple_choice"
    if re.search(r"(true\s*or\s*false|判断正误|对错|true/false)", lowered):
        return "binary"
    if re.search(r"(yes\s*or\s*no|是或否|是否|对不对)", lowered):
        return "binary"
    if any(token in lowered for token in ["why", "how", "why", "解释", "推理", "计算", "阅读"]):
        return "reasoning_reading"
    if len(text) <= 4:
        return "unknown"
    return "reasoning_reading"
