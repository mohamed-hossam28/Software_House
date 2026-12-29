"""Process-local scripted builds. Each graph invocation ends at a safe boundary."""

from datetime import datetime, timezone
from threading import RLock
from typing import Literal, TypedDict
from uuid import uuid4

from fastapi import HTTPException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, StrictBool, ValidationError

from backend.specialists import REQUIREMENTS, Invocation, Specialist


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
    approved: bool | None
    assignment: dict | None
    submission: dict | None
    review: dict | None
    result: dict | None
    stages: list[dict]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _approval(state: BuildState):
    approved = interrupt({"decision_id": state["decision_id"], "prompt": state["prompt"]})
    return {"approved": approved, "decision_id": None}


def _stage(name, status="completed"):
    return {"name": name, "status": status}


class BuildManager:
    def __init__(self, checkpointer=None, registry: dict[str, Specialist] | None = None):
        self.registry = {"requirements": REQUIREMENTS} if registry is None else dict(registry)
        graph = StateGraph(BuildState)
        graph.add_node("orchestrator", self._orchestrate)
        graph.add_node("approval", _approval)
        graph.add_node("specialist", self._dispatch)
        graph.add_edge(START, "orchestrator")
        graph.add_edge("approval", "orchestrator")
        graph.add_edge("specialist", "orchestrator")
        self.graph = graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
        self.run_ids = {}
        self.active = None
        self.lock = RLock()

    def _orchestrate(self, state: BuildState) -> Command[Literal["approval", "specialist", "__end__"]]:
        if state["approved"] is None:
            return Command(goto="approval", update={
                "status": "waiting_for_user", "decision_id": str(uuid4()), "updated_at": _now(),
                "stages": [_stage("Request reviewed"), _stage("Your approval", "pending")],
            })
        if state["assignment"] is not None:
            return self._review(state)

        stages = [state["stages"][0], _stage("Your approval", "completed" if state["approved"] else "skipped")]
        if not state["approved"]:
            return Command(goto=END, update={"status": "cancelled", "stages": stages, "updated_at": _now()})

        request = Invocation(
            invocation_id=str(uuid4()), project_id=state["run_id"], revision=state["revision"],
            ticket_id="requirements-summary", role="requirements", capability="summarize_request",
            permissions=["read_prompt"], dependencies=[], context_refs=["approved_prompt"],
            budget_ref="build", remaining_tokens=300_000, prompt=state["prompt"],
        )
        specialist = self.registry.get(request.role)
        if specialist is None or request.capability not in specialist.capabilities:
            reason = "Unknown specialist" if specialist is None else "Unsupported capability"
            return self._reject(request, stages, reason)
        try:
            assignment = specialist.input_schema.model_validate(request.model_dump())
        except ValidationError:
            return self._reject(request, stages, "Invalid assignment")
        return Command(goto="specialist", update={
            "assignment": assignment.model_dump(mode="json"), "status": "running",
            "stages": stages + [_stage("Requirements dispatched")], "updated_at": _now(),
        })

    def _dispatch(self, state: BuildState):
        assignment = state["assignment"]
        specialist = self.registry[assignment["role"]]
        try:
            request = specialist.input_schema.model_validate(assignment)
            response = specialist.entry_point(request)
            result = specialist.output_schema.model_validate(response)
            return {"submission": result.model_dump(mode="json")}
        except Exception:
            # Never checkpoint an untrusted payload or expose specialist exception details.
            return {"submission": None}

    def _reject(self, request, stages, reason):
        return Command(goto=END, update={
            "status": "failed", "updated_at": _now(), "submission": None,
            "review": {"invocation_id": request.invocation_id, "accepted": False, "reason": reason},
            "stages": stages + [_stage("Orchestrator review", "failed")],
        })

    def _review(self, state: BuildState):
        assignment = state["assignment"]
        specialist = self.registry[assignment["role"]]
        request = specialist.input_schema.model_validate(assignment)
        stages = state["stages"]
        if state["submission"] is None:
            return self._reject(request, stages, "Invalid specialist response")
        result = specialist.output_schema.model_validate(state["submission"])
        if result.invocation_id != request.invocation_id:
            return self._reject(request, stages, "Invocation mismatch")
        if result.usage.input_tokens + result.usage.output_tokens > request.remaining_tokens:
            return self._reject(request, stages, "Token budget exceeded")
        if (result.status != "submitted" or result.problems or not result.artifacts
                or not result.evidence or not set(result.evidence).issubset(request.context_refs)):
            return self._reject(request, stages, "Incomplete or unsupported submission")
        return Command(goto=END, update={
            "status": "completed", "updated_at": _now(), "submission": None,
            "review": {"invocation_id": request.invocation_id, "accepted": True},
            "result": result.model_dump(mode="json"),
            "stages": stages + [_stage("Orchestrator review")],
        })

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
                               updated_at=now, status="running", decision_id=None, approved=None,
                               assignment=None, submission=None, review=None, result=None, stages=[])
            self.graph.invoke(state, {"configurable": {"thread_id": run_id}})
            self.run_ids[run_id] = None
            self.active = run_id
            return self.detail(run_id)

    def detail(self, run_id):
        with self.lock:
            state = self.graph.get_state(self._config(run_id)).values
            return {
                **{key: value for key, value in state.items() if key not in ("assignment", "submission", "approved")},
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
