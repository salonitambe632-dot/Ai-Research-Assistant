"""Quality evaluation. Runs each topic end-to-end (auto-approving both human checkpoints) and reports:

  • faithfulness   – LLM-judge: share of claims in the report supported by the evidence
  • citation_valid – share of [n] citations that point to a real source
  • issues first→final – verifier issues on the first draft vs the final draft (value of the verifier loop)
  • sources, latency, tokens

    python eval.py            # writes eval_results.csv
"""
import csv
import re
import statistics
import time
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from agents import build_source_index
from graph import build_graph
from llm import get_llm

try:
    from langchain_core.callbacks import UsageMetadataCallbackHandler
except ImportError:  # older langchain-core
    UsageMetadataCallbackHandler = None

TOPICS = [
    "How are enterprises using retrieval-augmented generation for internal search?",
    "Main approaches to evaluating large language model agents",
    "Impact of UPI on digital payments in India",
    "Advantages and risks of vector databases",
    "How does LangGraph differ from plain LangChain chains?",
]


class Judge(BaseModel):
    total_claims: int = Field(description="Number of distinct factual claims in the REPORT")
    supported_claims: int = Field(description="How many of them are supported by the EVIDENCE")


def judge(report: str, findings: list) -> float:
    evidence = "\n\n".join(f"Q: {f['question']}\n{f['answer']}" for f in findings)
    result = get_llm().with_structured_output(Judge).invoke([
        SystemMessage(content="Count the factual claims in the REPORT and how many are supported by the EVIDENCE."),
        HumanMessage(content=f"EVIDENCE:\n{evidence}\n\nREPORT:\n{report}"),
    ])
    return min(1.0, result.supported_claims / result.total_claims) if result.total_claims else 1.0


def run_case(topic: str) -> dict:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    handler = UsageMetadataCallbackHandler() if UsageMetadataCallbackHandler else None
    if handler:
        config["callbacks"] = [handler]

    start = time.time()
    result = graph.invoke({"topic": topic, "language": "English"}, config)
    while "__interrupt__" in result:                       # auto-approve both human checkpoints
        result = graph.invoke(Command(resume={"action": "approve"}), config)
    elapsed = time.time() - start

    values = graph.get_state(config).values
    draft, findings = values["draft"], values["findings"]
    index = build_source_index(findings)
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", draft)]
    history = values.get("verification_history", [0])
    tokens = sum(u.get("total_tokens", 0) for u in handler.usage_metadata.values()) if handler else None

    return {
        "topic": topic,
        "faithfulness": round(judge(draft, findings), 3),
        "citation_valid": round(sum(1 <= n <= len(index) for n in cited) / len(cited), 3) if cited else 0.0,
        "issues_first": history[0],
        "issues_final": history[-1],
        "sources": len(index),
        "latency_s": round(elapsed, 1),
        "tokens": tokens,
    }


def main():
    rows = []
    for topic in TOPICS:
        print(f"▶ {topic}")
        try:
            row = run_case(topic)
        except Exception as exc:
            print(f"  ✖ failed: {exc}")
            continue
        rows.append(row)
        print(f"  {row}")

    if not rows:
        return
    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    avg = lambda k: round(statistics.mean(r[k] for r in rows if r[k] is not None), 2)
    print("\n══════ SUMMARY ══════")
    print(f"Runs: {len(rows)}")
    print(f"Faithfulness:      {avg('faithfulness')}")
    print(f"Valid citations:   {avg('citation_valid')}")
    print(f"Verifier issues:   {avg('issues_first')} (first draft) → {avg('issues_final')} (final)")
    print(f"Avg latency (s):   {avg('latency_s')}")
    print("Saved eval_results.csv")


if __name__ == "__main__":
    main()
