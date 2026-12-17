"""FastAPI wrapper: HITL becomes a two-call protocol.   uvicorn api:app --reload"""
import uuid

from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel

from graph import build_graph

app = FastAPI(title="AI Research Assistant")
graph = build_graph()


class StartRequest(BaseModel):
    topic: str
    language: str = "English"


class ResumeRequest(BaseModel):
    # plan_review: {"action": "approve"} | {"action": "edit", "plan": [...]}
    # final_review: {"action": "approve"} | {"action": "revise", "feedback": "..."}
    decision: dict


def _respond(thread_id: str, result: dict):
    if "__interrupt__" in result:
        return {"thread_id": thread_id, "status": "waiting_for_human",
                "interrupt": result["__interrupt__"][0].value}
    return {"thread_id": thread_id, "status": "done", "report": result.get("final_report")}


@app.post("/research")
def start(req: StartRequest):
    thread_id = str(uuid.uuid4())
    result = graph.invoke({"topic": req.topic, "language": req.language},
                          {"configurable": {"thread_id": thread_id}})
    return _respond(thread_id, result)


@app.post("/research/{thread_id}/resume")
def resume(thread_id: str, req: ResumeRequest):
    config = {"configurable": {"thread_id": thread_id}}
    if not graph.get_state(config).next:
        raise HTTPException(404, "No paused run for this thread_id")
    return _respond(thread_id, graph.invoke(Command(resume=req.decision), config))
