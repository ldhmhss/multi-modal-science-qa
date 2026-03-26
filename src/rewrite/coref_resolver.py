from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.schemas import ContextTurnRecord

ORDER_REF_PATTERN = re.compile(r"(上上[一]?[道题]|前两道题|上一道题|上一题|上一个题)")
THIS_REF_PATTERN = re.compile(r"(这道题|这题|当前这题)")
FEATURE_REF_PATTERN = re.compile(
    r"(?:上一道|上一题|上道|一道|那道|这道|前一|前一道)?([\u4e00-\u9fa5A-Za-z0-9]{1,4})题"
)
FEATURE_STOP_WORDS = {
    "上一道",
    "上一",
    "这道",
    "这题",
    "这个",
    "那道",
    "那题",
    "前一",
    "上上",
}


@dataclass(slots=True)
class CorefResolution:
    success: bool
    resolved_map: dict[str, ContextTurnRecord] = field(default_factory=dict)
    unresolved_refs: list[str] = field(default_factory=list)
    reason: str = ""


def _contains_feature(record: ContextTurnRecord, feature: str) -> bool:
    haystack = " ".join(
        [
            record.user_question,
            record.system_response,
            record.question,
            record.solution,
            record.answer,
        ]
    )
    return feature in haystack


def resolve_coreferences(question: str, history: list[ContextTurnRecord]) -> CorefResolution:
    if not history:
        return CorefResolution(success=False, unresolved_refs=["history_empty"], reason="history_empty")

    text = question or ""
    resolved: dict[str, ContextTurnRecord] = {}
    unresolved: list[str] = []
    reasons: list[str] = []

    # order reference
    order_match = ORDER_REF_PATTERN.search(text)
    if order_match:
        token = order_match.group(0)
        offset = 2 if ("上上" in token or "前两道" in token) else 1
        index = len(history) - 1 - offset
        if index >= 0:
            resolved["order_ref"] = history[index]
            reasons.append("resolved_order_reference")
        else:
            unresolved.append(token)

    # this reference -> latest turn
    if THIS_REF_PATTERN.search(text):
        resolved["this_ref"] = history[-1]
        reasons.append("resolved_this_reference")

    # feature references (e.g., 西瓜题)
    for match in FEATURE_REF_PATTERN.finditer(text):
        feature = match.group(1)
        if feature in FEATURE_STOP_WORDS:
            continue
        if any(stop in feature for stop in FEATURE_STOP_WORDS):
            continue
        key = f"feature_ref:{feature}"
        found = None
        for record in reversed(history):
            if _contains_feature(record, feature):
                found = record
                break
        if found:
            resolved[key] = found
            reasons.append(f"resolved_feature_reference:{feature}")
        else:
            unresolved.append(f"{feature}题")

    # if only deictic words appear but no explicit resolution
    if not resolved and any(token in text for token in ["这道题", "上一道题", "那道题", "它"]):
        unresolved.append("implicit_coreference")

    success = len(unresolved) == 0 and len(resolved) > 0
    return CorefResolution(
        success=success,
        resolved_map=resolved,
        unresolved_refs=unresolved,
        reason=";".join(reasons) if reasons else "no_coreference_resolved",
    )
