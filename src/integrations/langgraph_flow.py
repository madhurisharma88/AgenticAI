"""Optional LangGraph integration; requires `pip install langgraph`."""
def build_reliability_graph():
    try:
        from typing import TypedDict
        from langgraph.graph import StateGraph, END
    except ImportError as exc:
        raise RuntimeError("Install optional dependency: pip install langgraph") from exc

    class State(TypedDict, total=False):
        p_success: float
        action: str
        validated: bool
        recovery_attempts: int

    def assess(state: State):
        p = float(state.get("p_success", 0.5))
        if p >= 0.80: action = "continue"
        elif p >= 0.50: action = "monitor_and_validate"
        else: action = "consider_reassignment"
        return {"action": action}

    def route(state: State):
        return "validate" if state.get("action") == "monitor_and_validate" else "finish"

    def validate(state: State):
        return {"validated": True}

    graph = StateGraph(State)
    graph.add_node("assess", assess)
    graph.add_node("validate", validate)
    graph.set_entry_point("assess")
    graph.add_conditional_edges("assess", route, {"validate": "validate", "finish": END})
    graph.add_edge("validate", END)
    return graph.compile()
