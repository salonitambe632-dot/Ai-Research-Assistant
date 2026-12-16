"""Shared graph state. Every agent reads from / writes to this object."""
import operator
from typing import Annotated, List, TypedDict


class Source(TypedDict):
    title: str
    url: str
    credibility: str   # "high" | "medium" | "low"


class Finding(TypedDict):
    question: str
    answer: str
    sources: List[Source]


class ResearchState(TypedDict, total=False):
    topic: str
    language: str                                        # report language, e.g. "English", "Marathi"
    plan: List[str]                                      # sub-questions (human may edit)
    findings: Annotated[List[Finding], operator.add]     # parallel researchers append
    draft: str
    verification: dict                                   # latest verifier result
    verification_history: Annotated[List[int], operator.add]  # #issues per verifier pass
    critique: dict                                       # critic's gaps / new questions
    replan_count: int
    revision_count: int
    human_feedback: str
    final_report: str


class ResearcherInput(TypedDict):
    """Payload sent to each parallel researcher via Send()."""
    topic: str
    question: str
