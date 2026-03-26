from __future__ import annotations

import re


def clean_inference_text(text: str) -> str:
    value = text or ""
    value = value.replace("\r\n", "\n").strip()
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value


def ensure_non_empty(text: str) -> str:
    value = clean_inference_text(text)
    if value:
        return value
    return "抱歉，当前未能生成有效答案，请稍后重试。"
