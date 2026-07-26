from langgraph.graph import StateGraph, END

from agents.state import AgentState
from agents.nodes import classify_query, retrieve, generate_answer, escalate


def route_after_classification(state: AgentState) -> str:
    return "retrieve" if state["query_type"] == "question" else "escalate"


def route_after_generation(state: AgentState) -> str:
    return END if state["confident"] else "escalate"


def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify", classify_query)
    graph.add_node('retrieve', retrieve)
    graph.add_node("generate", generate_answer)
    graph.add_node("escalate", escalate)

    graph.set_entry_point("classify")

    graph.add_conditional_edges(
        "classify",
        route_after_classification,
        {"retrieve": "retrieve", "escalate": "escalate"}
    )

    graph.add_edge("retrieve", "generate")

    graph.add_conditional_edges(
        "generate",
        route_after_generation,
        {END: END, "escalate": "escalate"}
    )

    graph.add_edge("escalate", END)

    return graph.compile()


