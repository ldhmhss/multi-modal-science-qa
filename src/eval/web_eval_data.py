from __future__ import annotations

from functools import lru_cache
import random
import re
from typing import Any

from src.ingest.loaders_ragqa import load_ragqa_records
from src.ingest.loaders_scienceqa import load_dataset1_records, load_dataset3_records, load_dataset4_records
from src.schemas import NormalizedQARecord

ROUTE_EVAL_TARGET_SIZE = 100
_ROUTE_HISTORY_USER_PREFIX = "鐢ㄦ埛:"
_ROUTE_HISTORY_ASSISTANT_PREFIX = "鍔╂墜:"

_ROUTE_SOLVE_MULTIPLE_CHOICE_QUESTIONS: list[str] = [
    "Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
    "What is the capital of France? A. London B. Berlin C. Paris D. Madrid",
    "Which is a mammal? A. Penguin B. Carp C. Salmon D. Bat",
    "Which of the following is NOT a primary color? A. Red B. Blue C. Yellow D. Green",
    "Which sentence best matches the main idea of the passage? A... B... C... D...",
    "选择正确答案：中国的首都是？ A. 上海 B. 广州 C. 北京 D. 深圳",
    "Which planet is known as the Red Planet? A. Earth B. Mars C. Venus D. Mercury",
    "Which gas do plants absorb from the air? A. Oxygen B. Nitrogen C. Carbon Dioxide D. Helium",
    "下列哪个是哺乳动物？ A. 企鹅 B. 鲤鱼 C. 鲨鱼 D. 海豚",
    "Which number is prime? A. 21 B. 27 C. 29 D. 33",
    "Which is a renewable energy source? A. Coal B. Wind C. Oil D. Natural gas",
    "Which punctuation mark ends a direct question? A. . B. , C. ? D. !",
    "Which fraction is largest? A. 3/7 B. 2/5 C. 5/9 D. 7/12",
    "Which continent is Egypt in? A. Europe B. Asia C. Africa D. South America",
    "Which organ pumps blood in the human body? A. Liver B. Lung C. Heart D. Kidney",
    "Which animal is an invertebrate? A. Dog B. Octopus C. Eagle D. Lizard",
    "Which unit is used to measure force? A. Joule B. Pascal C. Newton D. Watt",
    "Which angle is exactly 90 degrees? A. Acute angle B. Right angle C. Obtuse angle D. Reflex angle",
    "Which word is closest in meaning to rapid? A. Slow B. Quick C. Weak D. Quiet",
    "Which equation has slope 2 and intercept 3? A. y=2x+3 B. y=3x+2 C. y=x/2+3 D. y=2x-3",
    "Which of the following is an operating system? A. Python B. Linux C. HTML D. SQL",
    "Which metal is liquid at room temperature? A. Iron B. Copper C. Mercury D. Silver",
    "Who proposed the law of universal gravitation? A. Einstein B. Newton C. Galileo D. Tesla",
    "Which atmospheric layer helps block harmful UV radiation? A. Troposphere B. Mesosphere C. Ozone layer D. Exosphere",
    "Which shape always has four equal sides and four right angles? A. Rectangle B. Rhombus C. Square D. Trapezoid",
]

_ROUTE_SOLVE_BINARY_QUESTIONS: list[str] = [
    "Does the Earth orbit the Sun?",
    "Can plants make food through photosynthesis?",
    "True or False: The square root of 16 is 4.",
    "True or False: Sound can travel in vacuum.",
    "北京是中国的首都吗？",
    "Is this statement correct: Water freezes at 0C under standard pressure.",
    "Is this sentence complete: Because she was late.",
    "Is 17 an even number?",
    "True or False: A healthy adult human typically has 206 bones.",
    "True or False: Light travels faster than sound in air.",
    "Is a whale a fish?",
    "True or False: The sum of interior angles of a triangle is 180 degrees.",
    "Is Python a programming language?",
    "True or False: All prime numbers are odd.",
    "Can most metals conduct electricity?",
    "True or False: Bats are completely blind.",
    "Is the Pacific Ocean larger than the Atlantic Ocean?",
    "True or False: 0.5 is equal to 1/2.",
    "Can humans breathe in space without a spacesuit?",
    "True or False: The Moon is a star.",
    "For equation 2x + 3 = 11, is x = 4?",
    "True or False: Photosynthesis mainly occurs in chloroplasts.",
    "Is the Great Wall visible from the Moon with naked eyes?",
    "True or False: Every rectangle is a square.",
    "Is zero a positive integer?",
]

_ROUTE_SOLVE_REASONING_QUESTIONS: list[str] = [
    "If all A are B and some B are C, what can we conclude with certainty?",
    "A car runs 60 km in 1 hour. How far can it run in 2.5 hours at the same speed?",
    "Read: Xiaoming is taller than Xiaohong, and Xiaohong is taller than Xiaogang. Who is tallest?",
    "If x + 3 = 11, solve for x.",
    "A train travels 120 km in 2 hours. What is its average speed?",
    "Three consecutive integers sum to 45. What is the middle integer?",
    "A rectangle has perimeter 30 and length 9. What is its width?",
    "In recent times, social media has become a popular medium for many election campaigns. Based on the passage, what has social media become popular for?",
    "If 5 pens cost 20 yuan, what is the price of 8 pens at the same unit price?",
    "If today is Monday, what day of the week will it be after 10 days?",
    "Two numbers differ by 8 and their sum is 20. What are the numbers?",
    "A principal of 1000 earns simple interest at 5% per year for 2 years. What is the interest?",
    "In a mixture ratio of 2:3 with total 50 liters, how many liters are in the first part?",
    "If 3 machines make 3 toys in 3 minutes, how many toys can 9 machines make in 9 minutes?",
    "If p implies q and p is true, what can we conclude about q?",
    "Read: Tom studied every day and scored highest in class. What is the most likely reason for his result?",
    "A triangle has base 5 and height 8. What is its area?",
    "Find the next number in the sequence: 2, 4, 8, 16, ?",
    "What is the probability of getting at least one head in two fair coin tosses?",
    "Convert 72 km/h to m/s.",
    "A jacket costs 250 yuan and is discounted by 20%. What is the sale price?",
    "Which is larger, 3/4 or 5/8?",
    "If 2^x = 32, what is x?",
    "Solve the system: x + y = 10, x - y = 4.",
    "All cats are animals, and some animals are black. Can we conclude that some cats are black?",
]

_ROUTE_FOLLOWUP_CASES: list[tuple[str, list[str]]] = [
    (
        "Why was the answer West Virginia?",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} The answer is West Virginia.",
        ],
    ),
    (
        "Compared with the previous question, which one is harder?",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Please give me one Grade-8 geometry proof question.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} Sure, here is one geometry proof problem...",
        ],
    ),
    (
        "上一题为什么选C？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} 选择正确答案：中国的首都是？ A. 上海 B. 广州 C. 北京 D. 深圳",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} 正确答案是 C. 北京。",
        ],
    ),
    (
        "这个选项为什么不对？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} 下列哪个是哺乳动物？ A. 企鹅 B. 鲤鱼 C. 鲨鱼 D. 海豚",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} 正确答案是 D. 海豚。",
        ],
    ),
    (
        "刚才那道题的答案是怎么得出的？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} 圆的面积公式是什么？",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} 圆的面积是 pi*r^2。",
        ],
    ),
    (
        "这个句子为什么是病句？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Is this sentence complete: Because she was late.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} It is a fragment, not a complete sentence.",
        ],
    ),
    (
        "它和刚才那道题有什么区别？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Compare y=2x and y=x^2 in growth rate.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} The first is linear and the second is nonlinear.",
        ],
    ),
    (
        "我还是没懂上一步推理。",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} If x + 3 = 11, solve for x.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} x = 8 because subtracting 3 from both sides gives 8.",
        ],
    ),
    (
        "第三个问题再解释一下。",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} 第一题：If 2^x = 32, what is x?",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} x = 5.",
            f"{_ROUTE_HISTORY_USER_PREFIX} 第二题：Which is larger, 3/4 or 5/8?",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} 3/4 is larger.",
            f"{_ROUTE_HISTORY_USER_PREFIX} 第三题：A triangle has base 5 and height 8. What is its area?",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} Area is 20.",
        ],
    ),
    (
        "为什么答案是B？能详细讲讲吗？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Which word is closest in meaning to rapid? A. Slow B. Quick C. Weak D. Quiet",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} The answer is B. Quick.",
        ],
    ),
    (
        "这个“它”指的是什么？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Tom studied every day and scored highest in class.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} That means consistent effort likely improved his performance.",
        ],
    ),
    (
        "那这道题呢？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} 帮我解一下方程 x + 5 = 10。",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} x = 5。",
        ],
    ),
    (
        "What does that option refer to?",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Which gas do plants absorb? A. Oxygen B. Nitrogen C. Carbon Dioxide D. Helium",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} The answer is C. Carbon Dioxide.",
        ],
    ),
    (
        "上一道题我做错的原因是什么？",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} True or False: Every rectangle is a square.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} False. A rectangle does not require all sides to be equal.",
        ],
    ),
    (
        "Compared with the one you generated before, can you make this one harder?",
        [
            f"{_ROUTE_HISTORY_USER_PREFIX} Please generate one Grade-8 geometry proof question.",
            f"{_ROUTE_HISTORY_ASSISTANT_PREFIX} Sure, here is a basic proof problem.",
        ],
    ),
]

_ROUTE_GENERATE_QUESTIONS: list[str] = [
    "Please generate one Grade-8 geometry question with standard answer and explanation.",
    "Please generate one English reading-comprehension question at exam difficulty.",
    "出一道初中物理选择题，主题是牛顿运动定律，并给出答案。",
    "来一道高考数学压轴题，附带详细解析。",
    "生成一题七年级分式方程，含标准答案和评分点。",
    "生成一题八年级英语完形填空，并给出解析。",
    "帮我出一道中考化学实验题，附评分细则。",
    "Give me one SAT-style critical reading question with answer and explanation.",
    "请按“易中难”各出一道二次函数题。",
    "生成一题历史材料分析题，给出参考答案和评分标准。",
]


def _build_route_eval_dataset() -> list[dict[str, Any]]:
    dataset: list[dict[str, Any]] = []
    for idx, question in enumerate(_ROUTE_SOLVE_MULTIPLE_CHOICE_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"route_mc_{idx:03d}",
                "input": question,
                "history": [],
                "gold_question_type": "multiple_choice",
                "gold_intent": "solve_question_rag",
            }
        )
    for idx, question in enumerate(_ROUTE_SOLVE_BINARY_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"route_binary_{idx:03d}",
                "input": question,
                "history": [],
                "gold_question_type": "binary",
                "gold_intent": "solve_question_rag",
            }
        )
    for idx, question in enumerate(_ROUTE_SOLVE_REASONING_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"route_reasoning_{idx:03d}",
                "input": question,
                "history": [],
                "gold_question_type": "reasoning_reading",
                "gold_intent": "solve_question_rag",
            }
        )
    for idx, (question, history) in enumerate(_ROUTE_FOLLOWUP_CASES, start=1):
        dataset.append(
            {
                "id": f"route_followup_{idx:03d}",
                "input": question,
                "history": history,
                "gold_question_type": "other",
                "gold_intent": "follow_up_with_coreference",
            }
        )
    for idx, question in enumerate(_ROUTE_GENERATE_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"route_generate_{idx:03d}",
                "input": question,
                "history": [],
                "gold_question_type": "other",
                "gold_intent": "generate_question_rag",
            }
        )
    if len(dataset) != ROUTE_EVAL_TARGET_SIZE:
        raise ValueError(
            f"ROUTE_EVAL_DATASET size mismatch: expected {ROUTE_EVAL_TARGET_SIZE}, got {len(dataset)}"
        )
    return dataset


ROUTE_EVAL_DATASET: list[dict[str, Any]] = _build_route_eval_dataset()


FULL_CHAIN_EVAL_DATASET: list[dict[str, Any]] = [
    {
        "id": "full_mc_1",
        "input": "Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
        "history": [],
        "gold_intent": "solve_question_rag",
        "gold_question_type": "multiple_choice",
        "expected_pipeline": "RAG_SOLVE",
    },
    {
        "id": "full_tf_1",
        "input": "True or False: The square root of 16 is 4.",
        "history": [],
        "gold_intent": "solve_question_rag",
        "gold_question_type": "binary",
        "expected_pipeline": "RAG_SOLVE",
    },
    {
        "id": "full_reasoning_1",
        "input": "If all A are B and some B are C, what can we conclude with certainty?",
        "history": [],
        "gold_intent": "solve_question_rag",
        "gold_question_type": "reasoning_reading",
        "expected_pipeline": "RAG_SOLVE",
    },
    {
        "id": "full_followup_1",
        "input": "Why was the answer West Virginia?",
        "history": [
            "鐢ㄦ埛: Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
            "鍔╂墜: The answer is West Virginia.",
        ],
        "gold_intent": "follow_up_with_coreference",
        "gold_question_type": "other",
        "expected_pipeline": "CTX_REWRITE",
    },
    {
        "id": "full_generate_1",
        "input": "Please generate one Grade-8 geometry question with standard answer and explanation.",
        "history": [],
        "gold_intent": "generate_question_rag",
        "gold_question_type": "other",
        "expected_pipeline": "RAG_GENERATE",
    },
]


QUESTION_TYPE_SAMPLE_BANK: dict[str, list[dict[str, Any]]] = {
    "multiple_choice": [
        {
            "id": "mc_1",
            "input": "Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
            "history": [],
            "gold_question_type": "multiple_choice",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "mc_2",
            "input": "What is the capital of France? A. London B. Berlin C. Paris D. Madrid",
            "history": [],
            "gold_question_type": "multiple_choice",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "mc_3",
            "input": "Which is a mammal? A. Penguin B. Carp C. Salmon D. Bat",
            "history": [],
            "gold_question_type": "multiple_choice",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "mc_4",
            "input": "Which of the following is NOT a primary color? A.Red B.Blue C.Yellow D.Green",
            "history": [],
            "gold_question_type": "multiple_choice",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "mc_5",
            "input": "Which sentence best matches the main idea of the passage? A... B... C... D...",
            "history": [],
            "gold_question_type": "multiple_choice",
            "gold_intent": "solve_question_rag",
        },
    ],
    "yes_no": [
        {
            "id": "yn_1",
            "input": "Does the Earth orbit the Sun?",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "yn_2",
            "input": "Is this sentence complete: Because she was late.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "yn_3",
            "input": "Is this a sentence fragment? Choices: 0.no 1.yes",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "yn_4",
            "input": "Is this statement correct: Water freezes at 0掳C under standard pressure.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "yn_5",
            "input": "Can plants make food through photosynthesis?",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
    ],
    "true_false": [
        {
            "id": "tf_1",
            "input": "True or False: The square root of 16 is 4.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "tf_2",
            "input": "True or False: Jupiter's volume is more than 10,000 times as large as Mars.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "tf_3",
            "input": "True or False: The base angles of an isosceles triangle are equal.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "tf_4",
            "input": "True or False: Function y=x^2 is strictly increasing on all real numbers.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "tf_5",
            "input": "True or False: Sound can travel in vacuum.",
            "history": [],
            "gold_question_type": "binary",
            "gold_intent": "solve_question_rag",
        },
    ],
    "reasoning_reading": [
        {
            "id": "reason_1",
            "input": "In recent times, social media has become a popular medium for many election campaigns. Based on the paragraph, social media has become a popular medium for what?",
            "history": [],
            "gold_question_type": "reasoning_reading",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "reason_2",
            "input": "If all A are B and some B are C, what can we conclude with certainty?",
            "history": [],
            "gold_question_type": "reasoning_reading",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "reason_3",
            "input": "Read: Xiaoming is taller than Xiaohong, and Xiaohong is taller than Xiaogang. Who is tallest?",
            "history": [],
            "gold_question_type": "reasoning_reading",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "reason_4",
            "input": "If x + 3 = 11, solve for x.",
            "history": [],
            "gold_question_type": "reasoning_reading",
            "gold_intent": "solve_question_rag",
        },
        {
            "id": "reason_5",
            "input": "A car runs 60 km in 1 hour. How far can it run in 2.5 hours at the same speed?",
            "history": [],
            "gold_question_type": "reasoning_reading",
            "gold_intent": "solve_question_rag",
        },
    ],
}


PROMPT_EXAMPLES: list[dict[str, Any]] = [
    {
        "id": "qtype_mc_1",
        "input": "Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
        "history": [],
        "gold_question_type": "multiple_choice",
        "gold_intent": "solve_question_rag",
        "expected_pipeline": "RAG_SOLVE",
        "need_rewrite": False,
        "note": "Should route to RAG solving pipeline with multiple-choice type.",
    },
    {
        "id": "followup_example_1",
        "input": "Why was the answer West Virginia?",
        "history": [
            "鐢ㄦ埛: Which of these states is farthest north? West Virginia, Louisiana, Arizona, Oklahoma",
            "鍔╂墜: The answer is West Virginia.",
        ],
        "gold_question_type": "other",
        "gold_intent": "follow_up_with_coreference",
        "expected_pipeline": "CTX_REWRITE",
        "need_rewrite": True,
        "note": "Should trigger coreference rewrite before retrieval and inference.",
    },
    {
        "id": "generate_example_1",
        "input": "Please generate one English reading-comprehension question at exam difficulty.",
        "history": [],
        "gold_question_type": "other",
        "gold_intent": "generate_question_rag",
        "expected_pipeline": "RAG_GENERATE",
        "need_rewrite": False,
        "note": "Should route to RAG generation pipeline.",
    },
]


def get_question_type_samples(limit_per_type: int = 5) -> dict[str, list[dict[str, Any]]]:
    limit = max(1, int(limit_per_type))
    try:
        bank = get_real_question_type_bank()
        return {key: list(rows[:limit]) for key, rows in bank.items()}
    except Exception:
        out = {key: list(values[:limit]) for key, values in QUESTION_TYPE_SAMPLE_BANK.items()}
        binary_rows: list[dict[str, Any]] = []
        yes_rows = list(out.get("yes_no", []))
        tf_rows = list(out.get("true_false", []))
        for idx in range(max(len(yes_rows), len(tf_rows))):
            if idx < len(yes_rows):
                binary_rows.append(yes_rows[idx])
            if idx < len(tf_rows):
                binary_rows.append(tf_rows[idx])
        if binary_rows:
            out["binary"] = binary_rows[:limit]
        out.pop("yes_no", None)
        out.pop("true_false", None)
        return out


_WS_RE = re.compile(r"\s+")
_RAG_TARGET_PER_TYPE_DEFAULT = 200


def _clean_text(text: str, *, max_len: int | None = None) -> str:
    value = _WS_RE.sub(" ", str(text or "").strip())
    if max_len is not None and max_len > 0 and len(value) > max_len:
        return value[:max_len].rstrip()
    return value


def _choice_label(idx: int) -> str:
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if 0 <= idx < len(alpha):
        return alpha[idx]
    return str(idx + 1)


def _format_choice_question(record: NormalizedQARecord, *, force_binary_prefix: bool = False) -> str:
    stem = _clean_text(record.question)
    if force_binary_prefix:
        lowered = stem.lower()
        if "true or false" not in lowered and "yes or no" not in lowered:
            stem = f"True or False: {stem}"
    if not record.choices:
        return stem
    options = " ".join(f"{_choice_label(idx)}. {_clean_text(choice)}" for idx, choice in enumerate(record.choices[:8]))
    return f"{stem} {options}".strip()


def _to_eval_row(record: NormalizedQARecord, *, question_type: str, row_prefix: str, index: int) -> dict[str, Any]:
    if question_type == "reasoning_reading":
        user_input = _clean_text(record.question)
    elif question_type == "binary":
        user_input = _format_choice_question(
            record,
            force_binary_prefix=(record.source_dataset == "dataset3"),
        )
    else:
        user_input = _format_choice_question(record)

    return {
        "id": f"{row_prefix}_{index}",
        "input": user_input,
        "history": [],
        "gold_question_type": question_type,
        "gold_intent": "solve_question_rag",
        "answer_text": _clean_text(record.answer_text),
        "answer": _clean_text(record.answer_text),
        "context": str(record.context or ""),
        "source_dataset": record.source_dataset,
        "source_split": record.source_split,
        "record_id": record.record_id,
        "raw_id": record.raw_id,
        "task": record.task,
        "grade": str(record.grade or ""),
        "subject": str(record.subject or ""),
        "topic": str(record.topic or ""),
        "category": str(record.category or ""),
    }


def _sample_rows(rows: list[dict[str, Any]], limit: int, *, seed: int, salt: str) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    if len(rows) <= limit:
        return list(rows)
    rng = random.Random(f"{seed}:{salt}")
    indexes = list(range(len(rows)))
    rng.shuffle(indexes)
    return [rows[idx] for idx in indexes[:limit]]


def _interleave_by_type(grouped: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    queues = {key: list(rows) for key, rows in grouped.items()}
    ordered_keys = list(grouped.keys())
    out: list[dict[str, Any]] = []
    while True:
        progressed = False
        for key in ordered_keys:
            if queues[key]:
                out.append(queues[key].pop(0))
                progressed = True
        if not progressed:
            break
    return out


@lru_cache(maxsize=1)
def get_real_question_type_bank() -> dict[str, list[dict[str, Any]]]:
    mc_records = load_dataset1_records()
    tf_records = load_dataset3_records()
    yn_records = load_dataset4_records()
    rag_records = load_ragqa_records()

    multiple_choice_rows = [
        _to_eval_row(record, question_type="multiple_choice", row_prefix="mc_real", index=idx)
        for idx, record in enumerate(mc_records, start=1)
        if _clean_text(record.question)
    ]
    binary_tf_rows = [
        _to_eval_row(record, question_type="binary", row_prefix="binary_real", index=idx)
        for idx, record in enumerate(tf_records, start=1)
        if _clean_text(record.question)
    ]
    binary_yn_rows = [
        _to_eval_row(record, question_type="binary", row_prefix="binary_real_yn", index=idx)
        for idx, record in enumerate(yn_records, start=1)
        if _clean_text(record.question)
    ]
    binary_rows = _interleave_by_type({"tf": binary_tf_rows, "yn": binary_yn_rows})
    reasoning_rows = [
        _to_eval_row(record, question_type="reasoning_reading", row_prefix="reason_real", index=idx)
        for idx, record in enumerate(rag_records, start=1)
        if _clean_text(record.question)
    ]

    return {
        "multiple_choice": multiple_choice_rows,
        "binary": binary_rows,
        "reasoning_reading": reasoning_rows,
    }


@lru_cache(maxsize=8)
def get_rag_eval_dataset(target_per_type: int = _RAG_TARGET_PER_TYPE_DEFAULT, seed: int = 20260326) -> list[dict[str, Any]]:
    per_type = max(1, int(target_per_type))
    bank = get_real_question_type_bank()

    sampled = {
        "multiple_choice": _sample_rows(bank.get("multiple_choice", []), per_type, seed=seed, salt="mc"),
        "binary": _sample_rows(bank.get("binary", []), per_type, seed=seed, salt="binary"),
        "reasoning_reading": _sample_rows(bank.get("reasoning_reading", []), per_type, seed=seed, salt="reason"),
    }
    return _interleave_by_type(sampled)

