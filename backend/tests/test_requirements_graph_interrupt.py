"""Clarification at the real, checkpointed graph boundary."""

from dataclasses import replace

from langgraph.types import Command
import pytest

from backend.core.state import ProjectState, ProjectStatus
from backend.graph.graph import build_graph
from backend.providers.llm.scripted import ScriptedLLMProvider
from backend.tests.test_pipeline_graph import COMPLETE_SRS, scripted_providers


def _state(thread_id: str) -> ProjectState:
    state = ProjectState(project_id=thread_id, project_name="TodoGraph")
    state.requirements.raw_prompt = "Build a todo app."
    return state


def _providers_with_requirements(*replies):
    provider = ScriptedLLMProvider("requirements", calls=replies)
    return replace(scripted_providers(), requirements=provider), provider


def test_pending_round_is_checkpointed_before_interrupt_and_resumes_same_thread(workspace):
    asking = {**COMPLETE_SRS, "clarifying_questions": ["Web or mobile?", "Local or cloud?"]}
    providers, req = _providers_with_requirements(asking, COMPLETE_SRS)
    graph = build_graph(providers, workspace)
    config = {"configurable": {"thread_id": "clarify-once"}}

    events = list(graph.stream(_state("clarify-once"), config=config))
    snapshot = graph.get_state(config)
    paused = ProjectState(**snapshot.values)

    assert [node for event in events for node in event if node != "__interrupt__"] == ["requirements"]
    assert len(req.requests) == 1
    assert paused.hitl.questions == ["Web or mobile?", "Local or cloud?"]
    assert paused.status == ProjectStatus.AWAITING_HUMAN
    assert paused.clarfication_rounds == 0
    assert snapshot.interrupts

    resumed = list(graph.stream(Command(resume=["Web", "Local"]), config=config))
    final = ProjectState(**graph.get_state(config).values)

    assert "architecture" in [node for event in resumed for node in event]
    assert len(req.requests) == 2
    assert "Web or mobile?" in req.requests[1].user_message
    assert "Web" in req.requests[1].user_message
    assert final.clarfication_rounds == 1
    assert final.hitl.answers == ["Web", "Local"]


def test_three_answered_rounds_proceed_even_if_model_keeps_asking(workspace):
    asking = {**COMPLETE_SRS, "clarifying_questions": ["Which platform?"]}
    providers, req = _providers_with_requirements(asking, asking, asking, asking)
    graph = build_graph(providers, workspace)
    config = {"configurable": {"thread_id": "clarify-three"}}

    list(graph.stream(_state("clarify-three"), config=config))
    for _ in range(3):
        list(graph.stream(Command(resume=["Web"]), config=config))
    final = ProjectState(**graph.get_state(config).values)

    assert len(req.requests) == 4
    assert final.clarfication_rounds == 3
    assert final.requirements.clarifying_questions == []
    assert final.status != ProjectStatus.AWAITING_HUMAN


def test_incomplete_answer_batch_does_not_call_requirements_again(workspace):
    asking = {**COMPLETE_SRS, "clarifying_questions": ["Web or mobile?"]}
    providers, req = _providers_with_requirements(asking, COMPLETE_SRS)
    graph = build_graph(providers, workspace)
    config = {"configurable": {"thread_id": "clarify-invalid"}}

    list(graph.stream(_state("clarify-invalid"), config=config))
    with pytest.raises(ValueError, match="one nonempty answer"):
        list(graph.stream(Command(resume=["  "]), config=config))

    paused = ProjectState(**graph.get_state(config).values)
    assert len(req.requests) == 1
    assert paused.clarfication_rounds == 0
    assert paused.status == ProjectStatus.AWAITING_HUMAN
    assert graph.get_state(config).interrupts
