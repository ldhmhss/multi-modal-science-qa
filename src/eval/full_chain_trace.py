from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.context import ContextStore
from src.graph import GraphNodes, GraphRunner
from src.inference import LocalModelClient
from src.mcp_tools import ModelInferenceService

NEED_TYPE_LABELS = {
    "need1": "直接问答",
    "need2": "深度追问",
    "need3": "指代式提问",
    "need4": "智能出题",
    "unknown": "未知",
}

QUESTION_TYPE_LABELS = {
    "multiple_choice": "选择题",
    "choice": "选择题",
    "binary": "是非题",
    "reasoning_reading": "推理题",
    "reasoning": "推理题",
    "other": "其他",
    "generation": "智能出题",
    "unknown": "未知",
}

TRACE_NODE_LABELS = {
    "Start": "开始",
    "RouteJudgment": "路由判断",
    "Rewrite": "问题重写",
    "Retrieval": "检索",
    "Inference": "模型推理",
    "AgentFallback": "兜底回复",
    "Reject": "拒答",
    "Exception": "异常处理",
    "End": "结束",
}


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


def _round_overview(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "round_num": record.get("round_num"),
        "need_type": record.get("need_type", ""),
        "question_type": record.get("question_type", ""),
        "rewritten_question": record.get("rewritten_question", ""),
        "retrieval_indices_count": len(record.get("retrieval_indices", []) or []),
        "reference_round": record.get("reference_round"),
        "agent_trace": record.get("agent_trace", ""),
    }


def _extract_context_snapshot(store: ContextStore, session_id: str, user_question: str) -> dict[str, Any]:
    turns = store.get_session_turns(session_id)
    turn_dicts = [turn.model_dump(mode="json") for turn in turns]
    semantic_hits = store.semantic_get(
        session_id=session_id,
        query_text=user_question,
        top_k=3,
        threshold=0.0,
    )

    semantic_overview: list[dict[str, Any]] = []
    for hit in semantic_hits:
        record = hit.get("record", {}) if isinstance(hit, dict) else {}
        semantic_overview.append(
            {
                "score": hit.get("score", 0.0),
                "distance": hit.get("distance", 0.0),
                "round_num": record.get("round_num"),
                "need_type": record.get("need_type", ""),
                "question_type": record.get("question_type", ""),
                "user_question": record.get("user_question", ""),
            }
        )

    return {
        "total_rounds": len(turn_dicts),
        "latest_round": turn_dicts[-1] if turn_dicts else {},
        "rounds_overview": [_round_overview(item) for item in turn_dicts],
        "semantic_matches_top3": semantic_overview,
    }


def _timing_summary(state: dict[str, Any], *, fallback_turn_elapsed_ms: float) -> dict[str, Any]:
    raw_timing = state.get("timing")
    timing_obj = raw_timing if isinstance(raw_timing, dict) else {}
    node_elapsed_raw = timing_obj.get("node_elapsed_ms")
    milestones_raw = timing_obj.get("milestones_ms")
    node_elapsed = dict(node_elapsed_raw) if isinstance(node_elapsed_raw, dict) else {}
    milestones = dict(milestones_raw) if isinstance(milestones_raw, dict) else {}

    if "total_turn_elapsed_ms" not in milestones:
        milestones["total_turn_elapsed_ms"] = fallback_turn_elapsed_ms
    if "time_to_final_response_ms" not in milestones:
        milestones["time_to_final_response_ms"] = milestones["total_turn_elapsed_ms"]

    answer_elapsed = state.get("inference", {}).get("elapsed_ms") if isinstance(state.get("inference"), dict) else None
    if answer_elapsed is None:
        for key in ("Inference", "AgentFallback", "Reject", "Exception"):
            if key in node_elapsed:
                answer_elapsed = node_elapsed.get(key)
                break

    return {
        "time_to_route_ms": milestones.get("time_to_route_ms"),
        "time_to_retrieval_ms": milestones.get("time_to_retrieval_ms"),
        "time_to_final_response_ms": milestones.get("time_to_final_response_ms"),
        "total_turn_elapsed_ms": milestones.get("total_turn_elapsed_ms"),
        "route_elapsed_ms": node_elapsed.get("RouteJudgment"),
        "retrieval_elapsed_ms": (
            state.get("retrieval", {}).get("retrieval_elapsed_ms")
            if isinstance(state.get("retrieval"), dict)
            else None
        ),
        "retrieval_node_elapsed_ms": node_elapsed.get("Retrieval"),
        "answer_generation_elapsed_ms": answer_elapsed,
        "node_elapsed_ms": node_elapsed,
        "milestones_ms": milestones,
    }


def _final_response_source(trace: Any) -> str:
    trace_list = trace if isinstance(trace, list) else []
    if "Inference" in trace_list:
        return "模型推理"
    if "AgentFallback" in trace_list:
        return "兜底回复"
    if "Reject" in trace_list:
        return "拒答"
    if "Exception" in trace_list:
        return "异常处理"
    return "未知"


def _trace_labels(trace: Any) -> list[str]:
    trace_list = trace if isinstance(trace, list) else []
    return [TRACE_NODE_LABELS.get(str(node), str(node)) for node in trace_list]


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run full-chain graph trace for sequential QA turns.")
    parser.add_argument("--session-id", type=str, default=f"trace-{int(time.time())}")
    parser.add_argument("--questions-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-turns", type=int, default=0, help="Limit the number of sequential turns (0 means all).")
    parser.add_argument(
        "--model-mode",
        type=str,
        default=settings.model_inference_mode,
        choices=("auto", "local_only", "stub"),
        help="Inference mode for this trace run.",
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
    runner = GraphRunner(nodes=nodes)

    session_id = args.session_id.strip() or f"trace-{int(time.time())}"
    if not args.no_clean:
        context_store.clean_session(session_id=session_id)

    questions = load_question_sequence(args.questions_file)
    if args.max_turns and args.max_turns > 0:
        questions = questions[: args.max_turns]

    turns_output: list[dict[str, Any]] = []
    started_all = time.perf_counter()

    for idx, item in enumerate(questions, start=1):
        input_name = item["input_name"]
        user_question = item["user_question"]

        turn_started = time.perf_counter()
        state = runner.run_turn(session_id=session_id, user_question=user_question)
        turn_elapsed_ms = round((time.perf_counter() - turn_started) * 1000.0, 3)

        route = state.get("route", {}) if isinstance(state.get("route"), dict) else {}
        rewrite_result = state.get("rewrite_result", {}) if isinstance(state.get("rewrite_result"), dict) else {}
        retrieval = state.get("retrieval", {}) if isinstance(state.get("retrieval"), dict) else {}
        inference = state.get("inference", {}) if isinstance(state.get("inference"), dict) else {}
        latency = _timing_summary(state, fallback_turn_elapsed_ms=turn_elapsed_ms)

        need_type = str(state.get("need_type", route.get("need_type", "unknown")))
        question_type = str(state.get("question_type", route.get("question_type", "unknown")))
        context_snapshot = _extract_context_snapshot(context_store, session_id, user_question)

        turn_payload = {
            "turn_index": idx,
            "input_name": input_name,
            "user_question": user_question,
            "trace": state.get("trace", []),
            "trace_labels": _trace_labels(state.get("trace", [])),
            "status": state.get("status", ""),
            "route": {
                "need_type": need_type,
                "need_type_label": NEED_TYPE_LABELS.get(need_type, "未知"),
                "question_type": question_type,
                "question_type_label": QUESTION_TYPE_LABELS.get(question_type, "未知"),
                "confidence": route.get("confidence", 0.0),
                "elapsed_ms": route.get("elapsed_ms", latency.get("route_elapsed_ms")),
                "fallback_needed": route.get("fallback_needed", False),
                "fallback_scene": route.get("fallback_scene", ""),
                "reason": route.get("reason", ""),
                "score_breakdown": route.get("score_breakdown", {}),
                "metadata_hints": route.get("metadata_hints", {}),
            },
            "rewrite": rewrite_result,
            "retrieval": {
                "elapsed_ms": retrieval.get("retrieval_elapsed_ms", retrieval.get("elapsed_ms", None)),
                "node_elapsed_ms": retrieval.get("node_elapsed_ms", latency.get("retrieval_node_elapsed_ms")),
                "policy": retrieval.get("policy", {}),
                "hits_count": len(retrieval.get("hits", []) or []),
                "hits": retrieval.get("hits", []),
                "cache": retrieval.get("cache", {}),
            },
            "inference": inference,
            "model_inference_result": inference.get("inference_result", "") if isinstance(inference, dict) else "",
            "final_response": state.get("final_response", ""),
            "final_response_source": _final_response_source(state.get("trace", [])),
            "turn_elapsed_ms": turn_elapsed_ms,
            "latency": latency,
            "context_after_turn": context_snapshot,
        }
        turns_output.append(turn_payload)

        print(
            json.dumps(
                {
                    "轮次": idx,
                    "输入名称": input_name,
                    "需求类型编码": turn_payload["route"]["need_type"],
                    "需求类型": turn_payload["route"]["need_type_label"],
                    "题目类型编码": turn_payload["route"]["question_type"],
                    "题目类型": turn_payload["route"]["question_type_label"],
                    "重写是否成功": rewrite_result.get("success", None),
                    "检索命中数量": turn_payload["retrieval"]["hits_count"],
                    "检索模块本身耗时": turn_payload["retrieval"]["elapsed_ms"],
                    "到路由完成耗时": latency.get("time_to_route_ms"),
                    "到检索完成耗时": latency.get("time_to_retrieval_ms"),
                    "到最终响应耗时": latency.get("time_to_final_response_ms"),
                    "答案生成耗时": latency.get("answer_generation_elapsed_ms"),
                    "整轮总耗时": latency.get("total_turn_elapsed_ms"),
                    "链路轨迹": turn_payload["trace"],
                    "链路轨迹中文": turn_payload["trace_labels"],
                    "上下文累计轮数": context_snapshot["total_rounds"],
                    "最终返回来源": turn_payload["final_response_source"],
                    "模型推理原始返回": turn_payload["model_inference_result"],
                    "模型推理最终返回": turn_payload["final_response"],
                },
                ensure_ascii=False,
            )
        )

    total_elapsed_ms = round((time.perf_counter() - started_all) * 1000.0, 3)
    output = {
        "generated_at_ms": int(time.time() * 1000),
        "session_id": session_id,
        "model_inference_mode": args.model_mode,
        "total_turns": len(turns_output),
        "total_elapsed_ms": total_elapsed_ms,
        "turns": turns_output,
    }

    output_path = args.output
    if output_path is None:
        output_path = settings.log_dir / f"full_chain_trace_{session_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full trace to: {output_path}")


if __name__ == "__main__":
    main()
