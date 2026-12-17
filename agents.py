"""Graph nodes: planner, researcher, summarizer, verifier, critic, finalize + 2 human checkpoints."""
import os
import json
from typing import List, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from llm import get_llm
from state import Finding, ResearcherInput, ResearchState
from tools import TOOLS, TOOLS_BY_NAME, rate_source

MAX_SUBQUESTIONS = 2
MAX_TOOL_STEPS = 2      # tool-calling loop budget per sub-question
MAX_REVISIONS = 1       # automatic verifier -> summarizer retries
MAX_REPLANS = int(os.getenv("MAX_REPLANS", "0"))   # critic may trigger extra research this many times

# ───────────────────────────── Planner ─────────────────────────────

class Plan(BaseModel):
    sub_questions: List[str] = Field(description="3-4 focused, non-overlapping research questions")


def planner(state: ResearchState):
    llm = get_llm(fast=True).with_structured_output(Plan)
    plan = llm.invoke([
        SystemMessage(content="You are a research planner. Break the topic into focused, "
                              "non-overlapping sub-questions that together cover it well."),
        HumanMessage(content=state["topic"]),
    ])
    return {"plan": plan.sub_questions[:MAX_SUBQUESTIONS], "revision_count": 0, "replan_count": 0}

# ──────────────────── Human-in-the-loop #1: plan ────────────────────

def plan_review(state: ResearchState):
    """Resume value: {"action": "approve"} or {"action": "edit", "plan": [...]}"""
    decision = interrupt({"type": "plan_review", "topic": state["topic"], "plan": state["plan"]})
    if decision.get("action") == "edit" and decision.get("plan"):
        return {"plan": decision["plan"]}
    return {}

# ─────────────────────── Researcher (tool calling) ───────────────────────

RESEARCHER_PROMPT = (
    "You are a meticulous researcher with two tools:\n"
    "- search_my_docs: the user's private documents (use first if the question concerns their own material)\n"
    "- web_search: the public web\n"
    "Base your answer ONLY on tool results. Be concise and factual, include concrete facts/figures, "
    "and say clearly if evidence is thin or missing. If sources disagree, state the disagreement."
    " Keep your final answer under 150 words."
)


def _collect_sources(call: dict, output: str, sources: dict) -> None:
    """sources: url -> title"""
    if call["name"] in ("web_search", "search_my_docs"):
        try:
            for hit in json.loads(output):
                if isinstance(hit, dict) and hit.get("url"):
                    sources.setdefault(hit["url"], hit.get("title") or hit["url"])
        except (json.JSONDecodeError, TypeError):
            pass
    elif call["name"] == "fetch_page":
        url = call["args"].get("url")
        if url and not str(output).startswith("ERROR"):
            sources.setdefault(url, url)


def _research_loop(state: ResearcherInput, sources: dict) -> str:
    llm = get_llm(fast=True).bind_tools(TOOLS)
    messages = [
        SystemMessage(content=RESEARCHER_PROMPT),
        HumanMessage(content=f"Topic: {state['topic']}\nSub-question: {state['question']}"),
    ]
    for _ in range(MAX_TOOL_STEPS):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            tool = TOOLS_BY_NAME.get(call["name"])
            try:
                output = tool.invoke(call["args"]) if tool else f"ERROR: unknown tool {call['name']}"
            except Exception as exc:
                output = f"ERROR: {exc}"
            _collect_sources(call, str(output), sources)
            messages.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))
    # step budget exhausted -> force a final answer without tools
    messages.append(HumanMessage(content="Stop searching. Write your findings now from what you gathered."))
    return get_llm(fast=True).invoke(messages).content


def researcher(state: ResearcherInput):
    """Runs once per sub-question (in parallel, via Send). One failure never kills the whole run."""
    sources: dict = {}
    try:
        answer = _research_loop(state, sources)
    except Exception as exc:
        answer = f"(Research on this sub-question failed: {exc})"
    finding: Finding = {
        "question": state["question"],
        "answer": answer,
        "sources": [{"title": t, "url": u, "credibility": rate_source(u)} for u, t in sources.items()],
    }
    return {"findings": [finding]}

# ─────────────────────────── Summarizer ───────────────────────────

def build_source_index(findings: List[Finding]) -> dict:
    """url -> (number, title, credibility). One global numbering so [n] is consistent everywhere."""
    index: dict = {}
    for f in findings:
        for s in f["sources"]:
            index.setdefault(s["url"], (len(index) + 1, s["title"], s.get("credibility", "medium")))
    return index


def summarizer(state: ResearchState):
    findings = state["findings"]
    index = build_source_index(findings)

    blocks = []
    for f in findings:
        refs = ", ".join(f"[{index[s['url']][0]}] ({index[s['url']][2]} credibility)" for s in f["sources"]) \
            or "(no sources)"
        blocks.append(f"### {f['question']}\n{f['answer']}\nAvailable citations: {refs}")
    context = "\n\n".join(blocks)

    prompt = (
        f"Topic: {state['topic']}\n\nResearch findings:\n{context}\n\n"
        "Write a clear Markdown report: a short executive summary, key findings by theme, and "
        "a 'Limitations / open questions' section. Cite sources inline as [n]. "
        "Use ONLY facts present in the findings; do not invent numbers or citations. "
        "Prefer high-credibility sources; if a claim rests only on low-credibility sources, say so. "
        "If sources contradict each other, state the disagreement explicitly."
    )
    issues = state.get("verification", {}).get("issues") or []
    if state.get("draft") and (issues or state.get("human_feedback")):
        prompt += f"\n\nPrevious draft:\n{state['draft']}\n"
        if issues:
            prompt += "\nFix these verifier issues:\n- " + "\n- ".join(issues)
        if state.get("human_feedback"):
            prompt += f"\n\nReviewer feedback to address:\n{state['human_feedback']}"

    draft = get_llm(temperature=0.2).invoke([
        SystemMessage(content="You are a precise technical writer who never goes beyond the evidence."),
        HumanMessage(content=prompt),
    ]).content
    return {"draft": draft, "revision_count": state.get("revision_count", 0) + 1, "human_feedback": ""}

# ─────────────────────────── Verifier ───────────────────────────

class Verification(BaseModel):
    passed: bool = Field(description="True only if every claim is supported and citations are valid")
    issues: List[str] = Field(default_factory=list, description="Specific, actionable problems")


def verifier(state: ResearchState):
    index = build_source_index(state["findings"])
    low = [f"[{n}]" for (n, _, cred) in index.values() if cred == "low"]
    evidence = "\n\n".join(f"Q: {f['question']}\n{f['answer']}" for f in state["findings"])
    low_note = (f" Sources {', '.join(low)} are LOW credibility: flag any key claim that rests ONLY on them."
                if low else "")
    result = get_llm().with_structured_output(Verification).invoke([
        SystemMessage(content=(
            "You are a strict fact-checker. Compare the DRAFT to the EVIDENCE. Flag claims not "
            "supported by the evidence, invented figures, and citation numbers outside "
            f"[1]-[{len(index)}].{low_note} Do not nitpick style. "
            "Pass only if no substantive problems remain."
        )),
        HumanMessage(content=f"EVIDENCE:\n{evidence}\n\nDRAFT:\n{state['draft']}"),
    ])
    return {"verification": result.model_dump(), "verification_history": [len(result.issues)]}


def route_after_verification(state: ResearchState) -> Literal["summarizer", "critic"]:
    if state["verification"]["passed"] or state.get("revision_count", 0) > MAX_REVISIONS:
        return "critic"
    return "summarizer"

# ─────────────────────────── Critic (re-planning loop) ───────────────────────────

class Critique(BaseModel):
    gaps: List[str] = Field(default_factory=list,
                            description="Important aspects of the topic that are missing or one-sided (max 2)")
    new_questions: List[str] = Field(default_factory=list,
                                     description="Research questions that would fill those gaps (max 2); "
                                                 "leave empty if coverage is already good")


def critic(state: ResearchState):
    """Checks COVERAGE (the verifier checks TRUTH). May send the graph back for extra research."""
    if state.get("replan_count", 0) >= MAX_REPLANS:
        return {"critique": {**state.get("critique", {"gaps": []}), "new_questions": []}}
    result = get_llm(fast=True).with_structured_output(Critique).invoke([
        SystemMessage(content=("You are a critical reviewer. Given the topic, the research plan and the draft, "
                               "find important missing angles, counter-arguments or one-sided coverage. "
                               "Only propose new questions if a real gap exists.")),
        HumanMessage(content=f"Topic: {state['topic']}\nPlan: {state['plan']}\n\nDRAFT:\n{state['draft']}"),
    ])
    questions = result.new_questions[:2]
    return {
        "critique": {"gaps": result.gaps[:2], "new_questions": questions},
        "replan_count": state.get("replan_count", 0) + (1 if questions else 0),
    }


def route_after_critic(state: ResearchState):
    questions = state.get("critique", {}).get("new_questions") or []
    if questions:  # extra research, in parallel, then back through summarizer -> verifier -> critic
        return [Send("researcher", {"topic": state["topic"], "question": q}) for q in questions]
    return "final_review"

# ──────────────────── Human-in-the-loop #2: final approval ────────────────────

def final_review(state: ResearchState) -> Command[Literal["summarizer", "finalize"]]:
    """Resume value: {"action": "approve"} or {"action": "revise", "feedback": "..."}"""
    decision = interrupt({
        "type": "final_review",
        "draft": state["draft"],
        "verification": state["verification"],
        "verification_history": state.get("verification_history", []),
        "critique": state.get("critique", {}),
    })
    if decision.get("action") == "approve":
        return Command(goto="finalize")
    return Command(goto="summarizer", update={"human_feedback": decision.get("feedback", "")})


def finalize(state: ResearchState):
    report = state["draft"]
    language = state.get("language") or "English"
    if language.strip().lower() != "english":
        report = get_llm().invoke([
            SystemMessage(content=f"Translate the report into {language}. Keep the Markdown structure and every "
                                  "[n] citation marker unchanged. Do not add or remove information."),
            HumanMessage(content=report),
        ]).content
    index = build_source_index(state["findings"])
    refs = "\n".join(f"[{n}] {title} — {url} _({cred} credibility)_" for url, (n, title, cred) in index.items())
    return {"final_report": f"{report}\n\n## Sources\n{refs}"}
