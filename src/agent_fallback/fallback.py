from __future__ import annotations

import re
from typing import Any

from src.config import get_settings
from src.schemas import RetrievalPolicyDecision

STANDARD_REJECT_TEXT = (
    "抱歉，你提问的题目不在当前题库范围内，暂时无法解答，请更换题库内题目后再试。"
)


def decide_retrieval_action(
    max_score: float,
    fuzzy_low: float | None = None,
    fuzzy_high: float | None = None,
    top_margin: float | None = None,
) -> RetrievalPolicyDecision:
    settings = get_settings()
    low = settings.retrieval_fuzzy_low if fuzzy_low is None else float(fuzzy_low)
    high = settings.retrieval_fuzzy_high if fuzzy_high is None else float(fuzzy_high)

    score = max(0.0, min(1.0, float(max_score)))
    margin = max(0.0, float(top_margin or 0.0))
    if score >= high:
        return RetrievalPolicyDecision(
            action="answer",
            max_score=score,
            fuzzy_low=low,
            fuzzy_high=high,
        )
    if score >= low:
        # When confidence is in fuzzy band but top hit clearly outranks others,
        # we can still answer to reduce unnecessary fallback confirmations.
        if margin >= 0.08:
            return RetrievalPolicyDecision(
                action="answer",
                max_score=score,
                fuzzy_low=low,
                fuzzy_high=high,
            )
        return RetrievalPolicyDecision(
            action="fallback",
            max_score=score,
            fuzzy_low=low,
            fuzzy_high=high,
        )
    return RetrievalPolicyDecision(
        action="reject",
        max_score=score,
        fuzzy_low=low,
        fuzzy_high=high,
        reject_reason="score_below_threshold",
        reject_text=STANDARD_REJECT_TEXT,
    )


class AgentFallbackEngine:
    """One-step guidance for edge scenarios."""

    @staticmethod
    def _extract_question_only(raw_text: str) -> str:
        text = str(raw_text or "").replace("\r\n", "\n").strip()
        if not text:
            return ""

        patterns = [
            r"(?is)\bquestion\s*:\s*(.+?)(?:\n|$|\bchoices?\b\s*:|\banswerindex\b\s*:|\banswer\b\s*:|\bhint\b\s*:|\blecture\b\s*:|\bsolution\b\s*:)",
            r"(?is)题目\s*[:：]\s*(.+?)(?:\n|$|选项\s*[:：]|答案\s*[:：]|解析\s*[:：]|提示\s*[:：])",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                candidate = match.group(1).strip()
                if candidate:
                    return candidate[:260]

        cut = re.split(
            r"(?is)\b(choices?|answerindex|answer|hint|lecture|solution)\b\s*:|"
            r"(选项|答案|解析|提示)\s*[:：]",
            text,
            maxsplit=1,
        )[0].strip()
        cut = re.sub(r"(?is)^(question|题目)\s*[:：]\s*", "", cut).strip()
        if cut:
            first = cut.split("\n", 1)[0].strip()
            if first:
                return first[:260]

        for line in text.splitlines():
            current = line.strip()
            if not current:
                continue
            lowered = current.lower()
            if lowered.startswith(("answer", "solution", "hint", "lecture", "choices", "answerindex")):
                continue
            if current.startswith(("答案", "解析", "提示", "讲解", "选项")):
                continue
            current = re.sub(r"(?is)^(question|题目)\s*[:：]\s*", "", current).strip()
            current = re.split(
                r"(?is)\b(choices?|answerindex|answer|hint|lecture|solution)\b\s*:|"
                r"(选项|答案|解析|提示)\s*[:：]",
                current,
                maxsplit=1,
            )[0].strip()
            if current:
                return current[:260]
        return ""

    @staticmethod
    def _format_candidates(context: dict[str, Any]) -> str:
        candidates = context.get("candidates") or []
        if not isinstance(candidates, list) or not candidates:
            return ""
        lines: list[str] = []
        for idx, item in enumerate(candidates[:3], start=1):
            if isinstance(item, str):
                question = AgentFallbackEngine._extract_question_only(item)
            elif isinstance(item, dict):
                raw_text = str(item.get("question", "") or item.get("text", "")).strip()
                question = AgentFallbackEngine._extract_question_only(raw_text)
            else:
                question = ""
            if question:
                lines.append(f"{idx}. {question}")
        return "\n".join(lines)

    def generate(self, scene: str, user_question: str, context: dict[str, Any] | None = None) -> str:
        ctx = context or {}
        question = (user_question or "").strip()

        if scene == "route_fuzzy":
            return (
                "我还不能准确判断你的需求类型。请补充一句："
                "你是要我“直接解题”、还是“基于上一题继续追问”、还是“按条件出题”？"
            )

        if scene == "rewrite_fail":
            return (
                "我还无法唯一定位你指代的题目。请补充题干关键词或关键选项，"
                "例如“包含罗盘/木星体积的那题”。"
            )

        if scene == "retrieval_fuzzy":
            candidate_text = self._format_candidates(ctx)
            if candidate_text:
                return (
                    "我找到了几道相似题，请确认你指的是哪一道：\n"
                    f"{candidate_text}\n"
                    "回复序号即可，我再继续详细解答。"
                )
            return (
                "检索结果匹配度中等，我需要你补充更具体的题干关键词，"
                "例如年级、学科、主题或关键选项。"
            )

        return f"请补充更多信息，以便我继续处理你的问题：{question}"
