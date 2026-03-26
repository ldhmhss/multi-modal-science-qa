from __future__ import annotations

import math
import re
from dataclasses import dataclass

from src.schemas import RouteRequest

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

NEED_PROTOTYPES = {
    "need1": [
        "请回答这道题",
        "这道选择题答案是什么",
        "给出答案和解析",
        "which option is correct",
    ],
    "need2": [
        "为什么是这个答案",
        "我不理解你的解析",
        "请进一步解释上一个结论",
        "can you explain why",
    ],
    "need3": [
        "这道题的解析再说一下",
        "上一题为什么不一样",
        "刚才那道题是什么意思",
        "for that question explain again",
    ],
    "need4": [
        "按二年级地理出几道题",
        "给我找几道题练习",
        "按照主题生成题目",
        "generate practice questions by grade and subject",
    ],
}


@dataclass(slots=True)
class SemanticRouteResult:
    scores: dict[str, float]
    reason: str


def _tokens(text: str) -> set[str]:
    return {token for token in TOKEN_PATTERN.findall((text or "").lower()) if token.strip()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a.union(b))
    if union == 0:
        return 0.0
    return inter / union


def _semantic_score(text: str, prototypes: list[str]) -> float:
    query_tokens = _tokens(text)
    if not query_tokens:
        return 0.0
    scores = [_jaccard(query_tokens, _tokens(candidate)) for candidate in prototypes]
    return max(scores) if scores else 0.0


def adjust_by_semantics(
    request: RouteRequest,
    keyword_scores: dict[str, float],
    keyword_weight: float = 0.85,
) -> SemanticRouteResult:
    text = request.user_question or ""
    semantic_scores = {need: _semantic_score(text, examples) for need, examples in NEED_PROTOTYPES.items()}

    merged_scores: dict[str, float] = {}
    for need in ("need1", "need2", "need3", "need4"):
        base = keyword_scores.get(need, 0.0)
        semantic = semantic_scores.get(need, 0.0)
        merged = keyword_weight * base + (1.0 - keyword_weight) * semantic
        merged_scores[need] = max(0.0, min(1.0, merged))

    entropy = 0.0
    probs = list(merged_scores.values())
    s = sum(probs) or 1.0
    normalized = [p / s for p in probs]
    for p in normalized:
        if p > 0:
            entropy += -p * math.log(p + 1e-12)
    reason = f"semantic_adjustment_applied;entropy={entropy:.4f}"
    return SemanticRouteResult(scores=merged_scores, reason=reason)
