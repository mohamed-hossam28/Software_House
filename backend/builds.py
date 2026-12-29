"""Process-local scripted builds. Each graph invocation ends at a safe boundary."""

from datetime import datetime, timezone
from threading import RLock
from typing import TypedDict
from uuid import uuid4

from fastapi import HTTPException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, StrictBool


class Decision(BaseModel):
    revision: int = Field(strict=True, ge=1)
    decision_id: str
    approved: StrictBool


class BuildState(TypedDict):
    run_id: str
    revision: int
    prompt: str
    created_at: str
    updated_at: str
    status: str
    decision_id: str | None


def _now():
    return datetime.now(timezone.utc).isoformat()


def _review(state: BuildState):
    # Keep review work outside the node LangGraph restarts on resume.
    return {"status": "waiting_for_user", "decision_id": str(uuid4()), "updated_at": _now()}


def _approval(state: BuildState):
    approved = interrupt({"decision_id": state["decision_id"], "prompt": state["prompt"]})
    return {"status": "completed" if approved else "cancelled", "decision_id": None, "updated_at": _now()}


class BuildManager:
    def __init__(self, checkpointer=None):
        graph = StateGraph(BuildState)
        graph.add_node("review", _review)
        graph.add_node("approval", _approval)
        graph.add_edge(START, "review")
        graph.add_edge("review", "approval")
        graph.add_edge("approval", END)
        self.graph = graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
        self.run_ids = {}
        self.active = None
        self.lock = RLock()

    def _config(self, run_id):
        if run_id not in self.run_ids:
            raise HTTPException(404, "Build unavailable. Unfinished progress is lost on server shutdown.")
        return {"configurable": {"thread_id": run_id}}

    def start(self, prompt):
        if not prompt.strip():
            raise HTTPException(422, "Describe the app you want to build.")
        with self.lock:
            if self.active:
                raise HTTPException(409, "Approve or cancel the active build first.")
            run_id = str(uuid4())
            now = _now()
            state = BuildState(run_id=run_id, revision=1, prompt=prompt.strip(), created_at=now,
                               updated_at=now, status="running", decision_id=None)
            self.graph.invoke(state, {"configurable": {"thread_id": run_id}})
            self.run_ids[run_id] = None
            self.active = run_id
            return self.detail(run_id)

    def detail(self, run_id):
        with self.lock:
            state = self.graph.get_state(self._config(run_id)).values
            approval = {"completed": "completed", "cancelled": "skipped"}.get(state["status"], "pending")
            return {
                **state,
                "stages": [
                    {"name": "Request reviewed", "status": "completed"},
                    {"name": "Your approval", "status": approval},
                ],
                "agents": [], "written_files": [], "verification": None,
                "clarification": None, "preview": None, "output_path": None,
            }

    def list(self):
        with self.lock:
            return {"runs": [self.detail(run_id) for run_id in reversed(self.run_ids)]}

    def resume(self, run_id, decision: Decision):
        with self.lock:
            config = self._config(run_id)
            snapshot = self.graph.get_state(config)
            if (run_id != self.active or not snapshot.interrupts
                    or decision.revision != snapshot.values["revision"]
                    or decision.decision_id != snapshot.values["decision_id"]):
                raise HTTPException(409, "This approval is no longer active.")
            return self._finish(run_id, decision.approved)

    def cancel(self, run_id):
        with self.lock:
            if run_id != self.active:
                return self.detail(run_id)
            return self._finish(run_id, False)

    def _finish(self, run_id, approved):
        self.graph.invoke(Command(resume=approved), self._config(run_id))
        self.active = None
        return self.detail(run_id)
