"""Wires the agents into a LangGraph workflow (with a persistent SQLite checkpointer)."""
import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents import (critic, final_review, finalize, plan_review, planner, researcher,
                    route_after_critic, route_after_verification, summarizer, verifier)
from state import ResearchState

DATA_DIR = os.getenv("DATA_DIR", "data")


def default_checkpointer():
    """Paused runs survive restarts: state is stored in data/checkpoints.sqlite."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(os.path.join(DATA_DIR, "checkpoints.sqlite"), check_same_thread=False)
    return SqliteSaver(conn)


def fan_out(state: ResearchState):
    """Map step: one parallel researcher per approved sub-question."""
    return [Send("researcher", {"topic": state["topic"], "question": q}) for q in state["plan"]]


def build_graph(checkpointer=None):
    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("plan_review", plan_review)
    g.add_node("researcher", researcher)
    g.add_node("summarizer", summarizer)
    g.add_node("verifier", verifier)
    g.add_node("critic", critic)
    g.add_node("final_review", final_review)
    g.add_node("finalize", finalize)

    g.add_edge(START, "planner")
    g.add_edge("planner", "plan_review")
    g.add_conditional_edges("plan_review", fan_out, ["researcher"])
    g.add_edge("researcher", "summarizer")            # waits for ALL parallel researchers
    g.add_edge("summarizer", "verifier")
    g.add_conditional_edges("verifier", route_after_verification, ["summarizer", "critic"])
    g.add_conditional_edges("critic", route_after_critic, ["researcher", "final_review"])
    # final_review routes itself with Command(goto=...)
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer or default_checkpointer())


if __name__ == "__main__":
    from langgraph.checkpoint.memory import MemorySaver
    print(build_graph(MemorySaver()).get_graph().draw_mermaid())
