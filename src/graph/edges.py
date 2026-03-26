from __future__ import annotations

from src.graph.state import GraphState


def edge_after_route(state: GraphState) -> str:
    if state.get("error"):
        return "Exception"
    route = state.get("route", {}) or {}
    if str(route.get("intent", state.get("intent", ""))) == "other":
        return "Inference"
    if bool(route.get("fallback_needed")):
        return "AgentFallback"
    if bool(route.get("needs_rewrite")):
        return "Rewrite"
    return "Retrieval"


def edge_after_rewrite(state: GraphState) -> str:
    if state.get("error"):
        return "Exception"
    rewrite_result = state.get("rewrite_result", {}) or {}
    if not bool(rewrite_result.get("success")):
        return "AgentFallback"
    return "Retrieval"


def edge_after_retrieval(state: GraphState) -> str:
    if state.get("error"):
        return "Exception"
    policy = state.get("retrieval", {}).get("policy", {}) if isinstance(state.get("retrieval"), dict) else {}
    action = str(policy.get("action", "reject"))
    if action == "answer":
        return "Inference"
    if action == "fallback":
        return "AgentFallback"
    return "Reject"


def edge_after_inference(state: GraphState) -> str:
    if state.get("error"):
        return "Exception"
    inference = state.get("inference", {}) if isinstance(state.get("inference"), dict) else {}
    if int(inference.get("code", 500)) != 200:
        return "Exception"
    return "End"
