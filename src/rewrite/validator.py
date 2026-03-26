from __future__ import annotations

from dataclasses import dataclass

UNRESOLVED_TOKENS = ["这道题", "这题", "上一道题", "上一题", "那道题", "它", "这个答案", "这个解析"]


@dataclass(slots=True)
class RewriteValidation:
    valid: bool
    reason: str


def validate_rewrite(text: str) -> RewriteValidation:
    value = (text or "").strip()
    if not value:
        return RewriteValidation(valid=False, reason="empty_rewrite")
    if len(value) < 6:
        return RewriteValidation(valid=False, reason="rewrite_too_short")
    unresolved = [token for token in UNRESOLVED_TOKENS if token in value]
    if unresolved:
        return RewriteValidation(valid=False, reason=f"unresolved_tokens:{','.join(unresolved)}")
    return RewriteValidation(valid=True, reason="ok")
