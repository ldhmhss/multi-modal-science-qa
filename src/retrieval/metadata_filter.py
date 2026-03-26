from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from src.ingest.loaders_scienceqa import (
    SCIENCEQA_TASK_CLOSED_CHOICE,
    SCIENCEQA_TASK_TRUE_FALSE,
    SCIENCEQA_TASK_YES_NO,
)

if TYPE_CHECKING:
    from src.inference import LocalModelClient

_GRADE_DIGIT_PATTERN = re.compile(r"(?i)\bgrade\s*[:=]?\s*([0-9]{1,2})\b")
_GRADE_CN_PATTERN = re.compile(r"([一二两三四五六七八九十]{1,3})年级")
_GRADE_EN_WORD_PATTERN = re.compile(
    r"(?i)\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)\s+grade\b"
)
_KV_PATTERN = re.compile(
    r"(?im)\b(grade|subject|topic|category|年级|学科|科目|主题|类别|分类)\s*[:：=]\s*([^\n\r,，;；]+)"
)
_TRAILING_TASK_WORDS_PATTERN = re.compile(
    r"(?i)\s*(?:的题目|题目|题|questions?)\s*$"
)

_SUBJECT_ALIASES = {
    "socialscience": "social science",
    "socialstudies": "social science",
    "socstudies": "social science",
    "history": "social science",
    "geography": "social science",
    "economics": "social science",
    "civics": "social science",
    "社会科学": "social science",
    "社会学科": "social science",
    "社科": "social science",
    "地理": "social science",
    "历史": "social science",
    "经济": "social science",
    "公民": "social science",
    "languagescience": "language science",
    "languagearts": "language science",
    "english": "language science",
    "writing": "language science",
    "grammar": "language science",
    "语言科学": "language science",
    "语文": "language science",
    "英语": "language science",
    "写作": "language science",
    "naturalscience": "natural science",
    "science": "natural science",
    "biology": "natural science",
    "chemistry": "natural science",
    "physics": "natural science",
    "earthscience": "natural science",
    "自然科学": "natural science",
    "科学": "natural science",
    "生物": "natural science",
    "化学": "natural science",
    "物理": "natural science",
}

_TOPIC_ALIASES = {
    "writestrategies": "writing-strategies",
    "writingstrategy": "writing-strategies",
    "earthscience": "earth-science",
    "ushistory": "us-history",
    "referenceskills": "reference-skills",
    "unitsandmeasurement": "units-and-measurement",
    "scienceandengineeringpractices": "science-and-engineering-practices",
    "figurativelanguage": "figurative-language",
    "readingcomprehension": "reading-comprehension",
}

_CATEGORY_ALIASES = {
    "sentencesfragmentsandrunons": "Sentences, fragments, and run-ons",
    "statecapitals": "State capitals",
    "literarydevices": "Literary devices",
}

_CN_NUM = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_EN_GRADE_WORD_TO_NUM = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}

_IMPLICIT_SUBJECT_TOKENS = (
    "social science",
    "social studies",
    "natural science",
    "language science",
    "history",
    "geography",
    "economics",
    "civics",
    "language arts",
    "english",
    "biology",
    "physics",
    "chemistry",
    "社会科学",
    "社会学科",
    "社科",
    "地理",
    "历史",
    "语文",
    "英语",
    "物理",
    "化学",
    "生物",
    "科学",
)


def _compact_key(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(text or "").lower())


def _cleanup_value(value: str) -> str:
    cleaned = str(value or "").strip()
    cleaned = _TRAILING_TASK_WORDS_PATTERN.sub("", cleaned).strip()
    cleaned = cleaned.strip(" ,;:：，；。")
    return cleaned


def _parse_cn_number(token: str) -> int:
    value = str(token or "").strip()
    if not value:
        return 0
    value = value.replace("年级", "").strip()
    if not value:
        return 0
    if value in _CN_NUM:
        return _CN_NUM[value]
    if "十" not in value:
        return 0
    if value == "十":
        return 10
    if value.startswith("十"):
        return 10 + _CN_NUM.get(value[1:], 0)
    if value.endswith("十"):
        return _CN_NUM.get(value[:-1], 0) * 10
    left, right = value.split("十", 1)
    return _CN_NUM.get(left, 0) * 10 + _CN_NUM.get(right, 0)


def _normalize_grade(value: str) -> str:
    text = _cleanup_value(value)
    if not text:
        return ""

    direct = re.search(r"(?i)\bgrade\s*([0-9]{1,2})\b", text)
    if direct:
        return f"grade{int(direct.group(1))}"

    digits = re.search(r"\b([0-9]{1,2})\b", text)
    if digits:
        return f"grade{int(digits.group(1))}"

    en_word = _GRADE_EN_WORD_PATTERN.search(text)
    if en_word:
        parsed = _EN_GRADE_WORD_TO_NUM.get(en_word.group(1).lower(), 0)
        if parsed > 0:
            return f"grade{parsed}"

    cn = _GRADE_CN_PATTERN.search(text)
    if cn:
        parsed = _parse_cn_number(cn.group(1))
        if parsed > 0:
            return f"grade{parsed}"

    # Handles truncated cases like "二" or "十".
    parsed_short_cn = _parse_cn_number(text)
    if parsed_short_cn > 0:
        return f"grade{parsed_short_cn}"
    return ""


def _normalize_subject(value: str) -> str:
    text = _cleanup_value(value)
    if not text:
        return ""

    compact = _compact_key(text)
    if compact in _SUBJECT_ALIASES:
        return _SUBJECT_ALIASES[compact]

    lowered = re.sub(r"\s+", " ", text.lower())
    if lowered in {"natural science", "language science", "social science"}:
        return lowered
    return ""


def _normalize_topic(value: str) -> str:
    text = _cleanup_value(value)
    if not text:
        return ""

    compact = _compact_key(text)
    if compact in _TOPIC_ALIASES:
        return _TOPIC_ALIASES[compact]

    lowered = re.sub(r"\s+", "-", text.lower())
    lowered = lowered.replace("_", "-")
    lowered = re.sub(r"[^a-z0-9\-]+", "", lowered).strip("-")
    if lowered:
        return lowered

    # Common Chinese topics in current dataset.
    cn_map = {
        "地理": "geography",
        "生物": "biology",
        "物理": "physics",
        "化学": "chemistry",
        "写作": "writing-strategies",
    }
    return cn_map.get(text, "")


def _normalize_category(value: str) -> str:
    text = _cleanup_value(value)
    if not text:
        return ""
    compact = _compact_key(text)
    if compact in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[compact]
    return text


def _extract_key_values(text: str) -> dict[str, str]:
    source = str(text or "")
    out: dict[str, str] = {}
    for key_raw, value_raw in _KV_PATTERN.findall(source):
        key = str(key_raw or "").strip().lower()
        value = _cleanup_value(value_raw)
        if not value:
            continue
        if key in {"grade", "年级"}:
            out["grade"] = value
        elif key in {"subject", "学科", "科目"}:
            out["subject"] = value
        elif key in {"topic", "主题"}:
            out["topic"] = value
        elif key in {"category", "类别", "分类"}:
            out["category"] = value
    return out


def _extract_entities_by_rules(text: str) -> dict[str, str]:
    value = str(text or "")
    kv = _extract_key_values(value)
    out: dict[str, str] = {}

    grade_raw = kv.get("grade", "")
    if not grade_raw:
        m = _GRADE_DIGIT_PATTERN.search(value)
        if m:
            grade_raw = m.group(1)
        else:
            m_cn = _GRADE_CN_PATTERN.search(value)
            if m_cn:
                grade_raw = m_cn.group(0)
    grade = _normalize_grade(grade_raw)
    if grade:
        out["grade"] = grade

    subject = _normalize_subject(kv.get("subject", ""))
    if not subject:
        for token in _IMPLICIT_SUBJECT_TOKENS:
            if token.lower() in value.lower():
                subject = _normalize_subject(token)
                if subject:
                    break
    if subject:
        out["subject"] = subject

    topic = _normalize_topic(kv.get("topic", ""))
    if topic:
        out["topic"] = topic

    category = _normalize_category(kv.get("category", ""))
    if category:
        out["category"] = category

    return out


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    candidate = (text or "").strip()
    if not candidate:
        return None
    try:
        payload = json.loads(candidate)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", candidate)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _build_metadata_extraction_prompt(text: str) -> str:
    schema = {
        "grade": "",
        "subject": "",
        "topic": "",
        "category": "",
    }
    examples = [
        {
            "input": "出一道grade: grade2, subject: social science, topic: geography, category: Geography的题目",
            "output": {"grade": "grade2", "subject": "social science", "topic": "geography", "category": "Geography"},
        },
        {
            "input": "请按二年级地理主题出题，来一道练习题",
            "output": {"grade": "grade2", "subject": "social science", "topic": "geography", "category": ""},
        },
        {
            "input": "年级: 二, 学科: 社科，来一题",
            "output": {"grade": "grade2", "subject": "social science", "topic": "", "category": ""},
        },
        {
            "input": "Create one question for grade twelve, language arts, writing strategies.",
            "output": {"grade": "grade12", "subject": "language science", "topic": "writing-strategies", "category": ""},
        },
        {
            "input": "只按学科出题：natural science",
            "output": {"grade": "", "subject": "natural science", "topic": "", "category": ""},
        },
    ]
    prompt = (
        "You are a metadata parser for question-generation retrieval.\n"
        "Extract only these fields from user text: grade, subject, topic, category.\n"
        "Return STRICT JSON only. No markdown, no explanation.\n\n"
        "Normalization requirements:\n"
        "1) grade must be gradeN format, e.g. grade2, grade12.\n"
        "   Chinese values like 二年级 or 二 also map to grade2.\n"
        "2) subject must be one of: natural science, language science, social science.\n"
        "3) topic should be lowercase slug when possible, e.g. writing-strategies.\n"
        "4) If a field is missing or uncertain, return empty string.\n\n"
        f"Output JSON schema: {json.dumps(schema, ensure_ascii=False)}\n\n"
        "Few-shot examples:\n"
        f"{json.dumps(examples, ensure_ascii=False, indent=2)}\n\n"
        f"User text:\n{text}\n"
    )
    return prompt


def _extract_entities_by_model(text: str, model_client: LocalModelClient | None = None) -> dict[str, str]:
    source = str(text or "").strip()
    if not source:
        return {}

    client = model_client
    if client is None:
        try:
            from src.inference import LocalModelClient as _LocalModelClient
        except Exception:  # noqa: BLE001
            return {}
        client = _LocalModelClient()

    try:
        output = client.generate(
            prompt=_build_metadata_extraction_prompt(source),
            max_length=260,
            temperature=0.0,
        )
    except Exception:  # noqa: BLE001
        return {}

    payload = _extract_first_json_object(output.text)
    if payload is None:
        return {}
    if isinstance(payload.get("metadata"), dict):
        payload = payload.get("metadata", {})

    out: dict[str, str] = {}
    grade = _normalize_grade(str(payload.get("grade", "")))
    subject = _normalize_subject(str(payload.get("subject", "")))
    topic = _normalize_topic(str(payload.get("topic", "")))
    category = _normalize_category(str(payload.get("category", "")))
    if grade:
        out["grade"] = grade
    if subject:
        out["subject"] = subject
    if topic:
        out["topic"] = topic
    if category:
        out["category"] = category
    return out


def extract_metadata_entities(
    text: str,
    *,
    use_model: bool = False,
    model_client: LocalModelClient | None = None,
) -> dict[str, str]:
    rule_entities = _extract_entities_by_rules(text)
    if not use_model:
        return rule_entities

    # Model-first merge: model output can overwrite rule output.
    model_entities = _extract_entities_by_model(text, model_client=model_client)
    merged = dict(rule_entities)
    for key in ("grade", "subject", "topic", "category"):
        value = model_entities.get(key)
        if isinstance(value, str) and value.strip():
            merged[key] = value.strip()
    return merged


def _from_context(context_data: dict[str, Any] | None) -> dict[str, str]:
    if not context_data:
        return {}
    out: dict[str, str] = {}
    for key in ("grade", "subject", "topic", "category", "skill"):
        value = context_data.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = value.strip()
    return out


def build_metadata_filter(
    *,
    intent: str = "",
    need_type: str = "",
    user_question: str,
    rewritten_question: str = "",
    context_data: dict[str, Any] | None = None,
    use_model: bool = False,
    model_client: LocalModelClient | None = None,
) -> dict[str, Any]:
    """Build dynamic metadata filter according to route intent."""

    resolved_intent = (intent or "").strip().lower()
    if not resolved_intent:
        resolved_intent = {
            "need1": "solve_question_rag",
            "need2": "solve_question_rag",
            "need3": "follow_up_with_coreference",
            "need4": "generate_question_rag",
        }.get((need_type or "").strip().lower(), "other")

    if resolved_intent == "generate_question_rag":
        entities = extract_metadata_entities(
            rewritten_question or user_question,
            use_model=use_model,
            model_client=model_client,
        )
        # Generate should only search finetune_data (multiple_choice + binary).
        entities["dataset"] = "finetune_data"
        entities["task"] = {
            "$in": [
                SCIENCEQA_TASK_CLOSED_CHOICE,
                SCIENCEQA_TASK_YES_NO,
                SCIENCEQA_TASK_TRUE_FALSE,
            ]
        }
        return entities

    if resolved_intent == "solve_question_rag":
        return extract_metadata_entities(
            user_question,
            use_model=use_model,
            model_client=model_client,
        )

    if resolved_intent == "follow_up_with_coreference":
        from_context = _from_context(context_data)
        from_rewrite = extract_metadata_entities(
            rewritten_question or user_question,
            use_model=use_model,
            model_client=model_client,
        )
        merged = dict(from_context)
        merged.update(from_rewrite)
        return merged

    return {}

