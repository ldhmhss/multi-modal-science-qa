from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.context import ContextStore
from src.graph import GraphNodes
from src.inference import LocalModelClient
from src.mcp_tools import ModelInferenceService

VALID_NEED_TYPES = {"need1", "need2", "need3", "need4"}
DEFAULT_FALLBACK_RESPONSE = (
    "默认回复：当前轮推理未成功，已记录问题并返回兜底结果。"
)


def default_sequence_questions() -> list[dict[str, str]]:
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
    input5 = "上一题的答案为什么是这样子的"
    input6 = "给我出一道题目，地理题"
    input7 = (
        "question: Is this a sentence fragment?\n"
        "During the construction of Mount Rushmore, approximately eight hundred million pounds of rock from the mountain to create the monument.\n"
        "choices: ['no', 'yes']\n"
        "answer_index: 1\n"
        "answer_text: yes\n"
        "context: ''\n"
        "hint: ''\n"
        "image: None\n"
        "lecture: A sentence is a group of words that expresses a complete thought. The band I'm in has been rehearsing daily because we have a concert in two weeks. "
        "A sentence fragment is a group of words that does not express a complete thought. Rehearsing daily because we have a concert in two weeks. "
        "This fragment is missing a subject. It doesn't tell who is rehearsing. The band I'm in. This fragment is missing a verb. It doesn't tell what the band I'm in is doing. "
        "Because we have a concert in two weeks. This fragment is missing an independent clause. It doesn't tell what happened because of the concert.\n"
        "solution: This is a sentence fragment. It does not express a complete thought. During the construction of Mount Rushmore, approximately eight hundred million pounds "
        "of rock from the mountain to create the monument. Here is one way to fix the sentence fragment: During the construction of Mount Rushmore, approximately eight hundred "
        "million pounds of rock were removed from the mountain to create the monument.\n"
        "grade: grade12\n"
        "这道题的答案为什么是这样子的，帮我分析一下"
    )
    return [
        {"input_name": "输入1-数据集1", "user_question": dataset1_q},
        {"input_name": "输入2-数据集2", "user_question": dataset2_q},
        {"input_name": "输入3-数据集3", "user_question": dataset3_q},
        {"input_name": "输入4-数据集4", "user_question": dataset4_q},
        {"input_name": "输入5-追问", "user_question": input5},
        {"input_name": "输入6-智能出题", "user_question": input6},
        {"input_name": "输入7-带结构化信息的追问", "user_question": input7},
    ]


def load_question_sequence(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return default_sequence_questions()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("questions file must be a JSON array.")
    result: list[dict[str, str]] = []
    for idx, item in enumerate(raw, start=1):
        if isinstance(item, str):
            result.append({"input_name": f"输入{idx}", "user_question": item})
            continue
        if isinstance(item, dict):
            result.append(
                {
                    "input_name": str(item.get("input_name", f"输入{idx}")),
                    "user_question": str(item.get("user_question", "")).strip(),
                }
            )
    return [x for x in result if x["user_question"]]


def _append_trace(state: dict[str, Any], node_name: str) -> list[str]:
    trace = list(state.get("trace", [])) if isinstance(state.get("trace"), list) else []
    trace.append(node_name)
    return trace


def _round_seconds(value: float) -> float:
    return round(value, 6)


def _run_stage(
    state: dict[str, Any],
    *,
    node_name: str,
    func: Any,
) -> tuple[dict[str, Any], float, str]:
    started = time.perf_counter()
    error = ""
    try:
        next_state = func(state)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        next_state = {
            **state,
            "trace": _append_trace(state, node_name),
            "error": f"{node_name}_exception:{exc}",
        }
    elapsed_s = _round_seconds(time.perf_counter() - started)
    return next_state, elapsed_s, error


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Force route->RAG retrieval->inference for each turn and capture latency in seconds."
    )
    parser.add_argument("--session-id", type=str, default=f"forced-trace-{int(time.time())}")
    parser.add_argument("--questions-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-turns", type=int, default=0, help="Limit sequential turns (0 means all).")
    parser.add_argument(
        "--model-mode",
        type=str,
        default=settings.model_inference_mode,
        choices=("auto", "local_only", "stub"),
        help="Inference mode for this run.",
    )
    parser.add_argument(
        "--default-response",
        type=str,
        default=DEFAULT_FALLBACK_RESPONSE,
        help="Fallback answer when inference fails or returns empty.",
    )
    parser.add_argument("--no-clean", action="store_true", help="Do not clean session before running.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    context_store = ContextStore()
    model_client = LocalModelClient(model_path=settings.model_path, mode=args.model_mode)
    nodes = GraphNodes(
        context_store=context_store,
        model_service=ModelInferenceService(client=model_client),
    )

    session_id = args.session_id.strip() or f"forced-trace-{int(time.time())}"
    if not args.no_clean:
        context_store.clean_session(session_id=session_id)

    questions = load_question_sequence(args.questions_file)
    if args.max_turns > 0:
        questions = questions[: args.max_turns]

    started_all = time.perf_counter()
    turns_output: list[dict[str, Any]] = []

    for idx, item in enumerate(questions, start=1):
        input_name = item["input_name"]
        user_question = item["user_question"]

        turn_started = time.perf_counter()
        checkpoints: dict[str, float] = {}
        stage_elapsed_s: dict[str, float] = {
            "start_s": 0.0,
            "route_s": 0.0,
            "rewrite_s": 0.0,
            "retrieval_s": 0.0,
            "inference_s": 0.0,
            "end_s": 0.0,
        }
        stage_errors: dict[str, str] = {}

        state: dict[str, Any] = {"session_id": session_id, "user_question": user_question}

        state, stage_elapsed_s["start_s"], error = _run_stage(state, node_name="Start", func=nodes.start)
        if error:
            stage_errors["start"] = error
        checkpoints["after_start"] = _round_seconds(time.perf_counter() - turn_started)

        state, stage_elapsed_s["route_s"], error = _run_stage(
            state, node_name="RouteJudgment", func=nodes.route_judgment
        )
        if error:
            stage_errors["route"] = error
            state["route"] = {
                "need_type": "unknown",
                "question_type": "unknown",
                "fallback_needed": True,
                "reason": f"route_exception:{error}",
            }
            state["need_type"] = "unknown"
            state["question_type"] = "unknown"
        checkpoints["after_route"] = _round_seconds(time.perf_counter() - turn_started)

        route = state.get("route", {}) if isinstance(state.get("route"), dict) else {}
        rewrite_executed = bool(route.get("needs_rewrite"))
        if rewrite_executed:
            state, stage_elapsed_s["rewrite_s"], error = _run_stage(state, node_name="Rewrite", func=nodes.rewrite)
            if error:
                stage_errors["rewrite"] = error
            rewrite_result = state.get("rewrite_result", {}) if isinstance(state.get("rewrite_result"), dict) else {}
            if not rewrite_result.get("success"):
                state["rewritten_question"] = state.get("user_question", "")

        state, stage_elapsed_s["retrieval_s"], error = _run_stage(
            state, node_name="Retrieval", func=nodes.retrieval
        )
        if error:
            stage_errors["retrieval"] = error
            state["retrieval"] = {
                "hits": [],
                "policy": {"action": "answer_forced", "reason": f"retrieval_exception:{error}"},
                "cache": {},
                "elapsed_ms": 0.0,
            }
        checkpoints["after_retrieval"] = _round_seconds(time.perf_counter() - turn_started)

        forced_need_type = False
        if state.get("need_type") not in VALID_NEED_TYPES:
            state["need_type"] = "need1"
            forced_need_type = True

        state, stage_elapsed_s["inference_s"], error = _run_stage(
            state, node_name="Inference", func=nodes.inference
        )
        if error:
            stage_errors["inference"] = error
            state["inference"] = {
                "code": 500,
                "message": "inference_exception",
                "error": error,
            }

        inference = state.get("inference", {}) if isinstance(state.get("inference"), dict) else {}
        final_response = str(state.get("final_response", "") or "").strip()
        inference_defaulted = False
        if int(inference.get("code", 500)) != 200 or not final_response:
            final_response = args.default_response
            inference_defaulted = True
            state["final_response"] = final_response
        state.pop("error", None)
        checkpoints["after_final_response"] = _round_seconds(time.perf_counter() - turn_started)

        state, stage_elapsed_s["end_s"], error = _run_stage(state, node_name="End", func=nodes.end)
        if error:
            stage_errors["end"] = error
        checkpoints["after_end"] = _round_seconds(time.perf_counter() - turn_started)

        retrieval = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
        hits = retrieval.get("hits", [])
        policy = retrieval.get("policy", {}) if isinstance(retrieval.get("policy"), dict) else {}

        turn_output = {
            "turn_index": idx,
            "input_name": input_name,
            "user_question": user_question,
            "trace": state.get("trace", []),
            "status": state.get("status", ""),
            "route": state.get("route", {}),
            "rewrite": state.get("rewrite_result", {}),
            "retrieval": {
                "hits_count": len(hits) if isinstance(hits, list) else 0,
                "policy": policy,
                "elapsed_ms": retrieval.get("elapsed_ms"),
            },
            "inference": state.get("inference", {}),
            "final_response": state.get("final_response", ""),
            "forced_behavior": {
                "force_retrieval": True,
                "force_inference": True,
                "rewrite_executed": rewrite_executed,
                "forced_need_type_to_need1": forced_need_type,
                "inference_defaulted_response": inference_defaulted,
            },
            "latency_seconds": {
                "start_s": stage_elapsed_s["start_s"],
                "route_s": stage_elapsed_s["route_s"],
                "rewrite_s": stage_elapsed_s["rewrite_s"],
                "retrieval_s": stage_elapsed_s["retrieval_s"],
                "inference_s": stage_elapsed_s["inference_s"],
                "end_s": stage_elapsed_s["end_s"],
                "time_to_route_s": checkpoints.get("after_route", 0.0),
                "time_to_retrieval_s": checkpoints.get("after_retrieval", 0.0),
                "time_to_final_response_s": checkpoints.get("after_final_response", 0.0),
                "total_turn_s": checkpoints.get("after_end", 0.0),
            },
            "stage_errors": stage_errors,
        }
        turns_output.append(turn_output)

        print(
            json.dumps(
                {
                    "turn": idx,
                    "input_name": input_name,
                    "need_type": turn_output["route"].get("need_type"),
                    "question_type": turn_output["route"].get("question_type"),
                    "route_s": turn_output["latency_seconds"]["route_s"],
                    "retrieval_s": turn_output["latency_seconds"]["retrieval_s"],
                    "inference_s": turn_output["latency_seconds"]["inference_s"],
                    "time_to_final_response_s": turn_output["latency_seconds"]["time_to_final_response_s"],
                    "total_turn_s": turn_output["latency_seconds"]["total_turn_s"],
                    "retrieval_hits": turn_output["retrieval"]["hits_count"],
                    "retrieval_policy_action": policy.get("action"),
                    "defaulted_response": turn_output["forced_behavior"]["inference_defaulted_response"],
                },
                ensure_ascii=False,
            )
        )

    total_elapsed_s = _round_seconds(time.perf_counter() - started_all)
    output = {
        "generated_at_ms": int(time.time() * 1000),
        "session_id": session_id,
        "model_inference_mode": args.model_mode,
        "total_turns": len(turns_output),
        "total_elapsed_s": total_elapsed_s,
        "turns": turns_output,
    }

    output_path = args.output
    if output_path is None:
        output_path = settings.log_dir / f"forced_chain_trace_{session_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved forced trace to: {output_path}")


if __name__ == "__main__":
    main()
