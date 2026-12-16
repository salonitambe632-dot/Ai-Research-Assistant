"""CLI runner with human-in-the-loop prompts.

    python main.py "impact of RAG on enterprise search" --lang Marathi
"""
import argparse
import uuid

from langgraph.types import Command

from graph import build_graph

graph = build_graph()


def run(graph_input, config):
    """Stream node updates; return the interrupt payload if the graph paused."""
    payload = None
    for chunk in graph.stream(graph_input, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                payload = update[0].value
            else:
                print(f"  ✔ {node}")
    return payload


def ask_human(payload: dict) -> dict:
    if payload["type"] == "plan_review":
        print("\n📋 Proposed research plan:")
        for i, q in enumerate(payload["plan"], 1):
            print(f"  {i}. {q}")
        if input("\n[a]pprove or [e]dit? ").strip().lower().startswith("e"):
            print("Enter new sub-questions, one per line. Empty line to finish:")
            plan = []
            while (line := input("> ").strip()):
                plan.append(line)
            return {"action": "edit", "plan": plan}
        return {"action": "approve"}

    v, crit = payload["verification"], payload.get("critique", {})
    print("\n📝 DRAFT\n" + "─" * 60 + f"\n{payload['draft']}\n" + "─" * 60)
    print(f"🔍 Verifier: {'PASSED' if v['passed'] else 'ISSUES'}  (issues per pass: {payload['verification_history']})")
    for issue in v["issues"]:
        print(f"   - {issue}")
    for gap in crit.get("gaps", []):
        print(f"🧐 Critic noted: {gap}")
    if input("\n[a]pprove or [r]equest changes? ").strip().lower().startswith("r"):
        return {"action": "revise", "feedback": input("Feedback: ").strip()}
    return {"action": "approve"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("topic", nargs="*")
    parser.add_argument("--lang", default="English", help="Report language, e.g. Marathi, Hindi")
    args = parser.parse_args()
    topic = " ".join(args.topic) or input("Research topic: ")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"\n🚀 Starting… (thread {config['configurable']['thread_id']})")
    payload = run({"topic": topic, "language": args.lang}, config)
    while payload:
        payload = run(Command(resume=ask_human(payload)), config)

    report = graph.get_state(config).values["final_report"]
    with open("report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("\n✅ Final report saved to report.md\n")
    print(report)


if __name__ == "__main__":
    main()
