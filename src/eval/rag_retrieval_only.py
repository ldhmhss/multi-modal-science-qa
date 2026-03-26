from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.retrieval.retriever import Retriever


def default_questions() -> list[dict[str, str]]:
    dataset1_q = (
        "Which of these states is farthest north?\n"
        "Choices: ['West Virginia', 'Louisiana', 'Arizona', 'Oklahoma']"
    )
    dataset2_q = (
        "social media has become a popular medium for what ?\n"
        "Context: In recent times, social media has become a popular medium for many election campaigns. "
        "It not only allows candidates to reach out to a large section of the electorate, it is also a potent "
        "medium for people to express their opinion on the proposed policies and promises of candidates. "
        "Analyzing social media data is challenging as the text can be noisy, sparse and even multilingual. "
        "In addition, the information may not be completely trustworthy, particularly in the presence of propaganda, "
        "promotions and rumors. In this paper we describe our work for analyzing election campaigns using social media data. "
        "Using data from the 2012 US presidential elections and the 2013 Philippines General elections, we provide detailed "
        "experiments on our methods that use granger causality to identify topics that were most causal for public opinion and "
        "which in turn, give an interpretable insight into elections topics that were most important. "
        "Our system was deployed by the largest media organization in the Philippines during the 2013 General elections and using "
        "our work, the media house able to identify and report news stories much faster than competitors and reported higher TRP "
        "ratings during the election."
    )
    dataset3_q = (
        "Is the following statement about our solar system true or false?\n"
        "Jupiter's volume is more than 10,000 times as large as the volume of Mars."
    )
    dataset4_q = (
        "Is this a sentence fragment?\n"
        "During the construction of Mount Rushmore, approximately eight hundred million pounds of rock from the mountain "
        "to create the monument."
    )
    return [
        {"input_name": "输入1-数据集1", "user_question": dataset1_q},
        {"input_name": "输入2-数据集2", "user_question": dataset2_q},
        {"input_name": "输入3-数据集3", "user_question": dataset3_q},
        {"input_name": "输入4-数据集4", "user_question": dataset4_q},
    ]


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="RAG retrieval-only trace (no routing, no inference).")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _round(v: float) -> float:
    return round(v, 6)


def main() -> None:
    args = parse_args()
    settings = get_settings()

    retriever = Retriever()
    rows: list[dict[str, Any]] = []
    all_started = time.perf_counter()

    for idx, item in enumerate(default_questions(), start=1):
        q = item["user_question"]
        one_started = time.perf_counter()
        hits = retriever.retrieve(
            query=q,
            top_k=max(1, int(args.top_k)),
            threshold=float(args.threshold),
        )
        elapsed_s = _round(time.perf_counter() - one_started)

        row = {
            "turn_index": idx,
            "input_name": item["input_name"],
            "user_question": q,
            "retrieval_elapsed_s": elapsed_s,
            "hits_count": len(hits),
            "hits": hits,
        }
        rows.append(row)
        print(
            json.dumps(
                {
                    "turn": idx,
                    "input_name": item["input_name"],
                    "retrieval_elapsed_s": elapsed_s,
                    "hits_count": len(hits),
                },
                ensure_ascii=False,
            )
        )

    payload = {
        "generated_at_ms": int(time.time() * 1000),
        "top_k": int(args.top_k),
        "threshold": float(args.threshold),
        "total_elapsed_s": _round(time.perf_counter() - all_started),
        "results": rows,
    }
    output_path = args.output or (settings.log_dir / f"rag_retrieval_only_{int(time.time())}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved retrieval-only result to: {output_path}")


if __name__ == "__main__":
    main()
