from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from src.graph.edges import (
    edge_after_inference,
    edge_after_retrieval,
    edge_after_rewrite,
    edge_after_route,
)
from src.graph.nodes import GraphNodes
from src.graph.state import GraphState


def build_graph(nodes: GraphNodes | None = None):
    n = nodes or GraphNodes()
    graph = StateGraph(GraphState)

    graph.add_node("Start", n.start)
    graph.add_node("RouteJudgment", n.route_judgment)
    graph.add_node("Rewrite", n.rewrite)
    graph.add_node("Retrieval", n.retrieval)
    graph.add_node("Inference", n.inference)
    graph.add_node("AgentFallback", n.agent_fallback)
    graph.add_node("Reject", n.reject)
    graph.add_node("Exception", n.exception)
    graph.add_node("End", n.end)

    graph.set_entry_point("Start")
    graph.add_edge("Start", "RouteJudgment")

    graph.add_conditional_edges(
        "RouteJudgment",
        edge_after_route,
        {
            "Rewrite": "Rewrite",
            "Retrieval": "Retrieval",
            "Inference": "Inference",
            "AgentFallback": "AgentFallback",
            "Exception": "Exception",
        },
    )
    graph.add_conditional_edges(
        "Rewrite",
        edge_after_rewrite,
        {
            "Retrieval": "Retrieval",
            "AgentFallback": "AgentFallback",
            "Exception": "Exception",
        },
    )
    graph.add_conditional_edges(
        "Retrieval",
        edge_after_retrieval,
        {
            "Inference": "Inference",
            "AgentFallback": "AgentFallback",
            "Reject": "Reject",
            "Exception": "Exception",
        },
    )
    graph.add_conditional_edges(
        "Inference",
        edge_after_inference,
        {
            "End": "End",
            "Exception": "Exception",
        },
    )

    graph.add_edge("AgentFallback", "End")
    graph.add_edge("Reject", "End")
    graph.add_edge("Exception", "End")
    graph.add_edge("End", END)

    return graph.compile()


class GraphRunner:
    def __init__(self, nodes: GraphNodes | None = None) -> None:
        self.nodes = nodes or GraphNodes()
        self.graph = build_graph(self.nodes)

    def run_turn(self, *, session_id: str, user_question: str) -> dict[str, Any]:
        initial_state: GraphState = {
            "session_id": session_id,
            "user_question": user_question,
        }
        result = self.graph.invoke(initial_state)
        return dict(result)
