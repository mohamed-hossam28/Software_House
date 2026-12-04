import logging
import os
import sys
from datetime import datetime, timezone
from threading import Lock
from typing import TYPE_CHECKING, Callable
from langgraph.types import interrupt

# Force workspace root on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Import the agents
from backend.agents.base import BaseAgent
from backend.agents.Requirements import RequirementsAgent
from backend.agents.architecture import ArchitectureAgent
from backend.agents.planner import PlannerAgent
from backend.agents.data_base import DatabaseAgent
from backend.agents.backend import BackendAgent
from backend.agents.frontend import FrontendAgent
from backend.agents.integration import IntegrationAgent
from backend.agents.docs import DocsAgent
from backend.agents.test import TestAgent, write_acceptance_tests

# Import core state and statuses
from backend.core.state import (
    ProjectState, ProjectStatus, RuntimeResult, RuntimeVerdict, SmokeCheckResult, SmokeCheckStatus,
    diff_state, final_status,
)
from backend.core.config import default_model_for, settings
from backend.core.workspace import Workspace
from backend.providers.llm.base import BaseLLMProvider

if TYPE_CHECKING:
    from backend.core.runtime import AppRunner
    from backend.core.runtime.browser import BrowserProbe
    from backend.agents.triage import RuntimeRepairer

logger = logging.getLogger(__name__)

#: Runtime verification's skip reason when an earlier stage already failed the run.
RUN_ALREADY_FAILED = "run already failed"


# ── Helpers ──────────────────────────────────────────────────────────────────────

def _state_from_dict(state: dict | ProjectState) -> ProjectState:
    """Reconstruct a ProjectState from a graph state dict or return as-is if already ProjectState."""
    if isinstance(state, ProjectState):
        return state
    return ProjectState(**state)


def _model_for(agent: str, provider: BaseLLMProvider | str, model: str | None) -> str:
    """
    The model *agent* sends to *provider*: *model* if given; otherwise the one
    settings resolve for the agent when *provider* is the agent's configured
    provider, else that provider's own default ("" for a provider instance,
    which then uses its own default).
    """
    if model:
        return model
    if not isinstance(provider, str):
        return ""
    llm = settings.agent_llm(agent)
    return llm.model if llm.provider == provider.lower().strip() else default_model_for(provider)


# ── Node Definitions ─────────────────────────────────────────────────────────

def make_requirements_node(provider: BaseLLMProvider | str, model: str | None = None) -> Callable[[dict], dict]:
    """
    Requirements node: runs the RequirementsAgent to generate the SRS.
    Receives full state dict, returns only changed fields as dict.
    """
    model, max_tokens = _model_for("requirements", provider, model), settings.req_max_tokens
    retries, backoff = settings.default_retries, settings.default_backoff

    def requirements_node(state: dict) -> dict:
        ps = _state_from_dict(state)
        agent = RequirementsAgent(
            provider=provider,
            model=model,
            max_tokens=max_tokens,
            retries=retries,
            backoff=backoff,
            temperature=0.0,
        )
        if ps.hitl and not ps.hitl.is_resolved and ps.clarfication_rounds < ps.max_clarfication_rounds:
            before = ps.model_copy(deep=True)
            # The previous Requirements invocation has already committed this round.
            # LangGraph resumes this same node with one validated answer batch.
            answers = interrupt({
                "questions": ps.hitl.questions,
                "reason": ps.hitl.reason,
                "round": ps.clarfication_rounds + 1,
            })
            if (not isinstance(answers, list) or len(answers) != len(ps.hitl.questions)
                    or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
                raise ValueError("Clarification requires one nonempty answer per question")
            ps.resume([answer.strip() for answer in answers])
            ps.clarfication_rounds += 1
            q_a_block = "\n\n## Clarifying Q&A:\n"
            for question, answer in zip(ps.hitl.questions, ps.hitl.answers):
                q_a_block += f"- **Question**: {question}\n  **Answer**: {answer}\n"
            ps.requirements.raw_prompt += q_a_block
            logger.info("[GraphNode] Running RequirementsAgent after clarification...")
            agent.run(ps)
            return diff_state(before, ps)
        logger.info("[GraphNode] Running RequirementsAgent...")
        return agent.run(state)

    return requirements_node


def make_architecture_node(provider: BaseLLMProvider | str, model: str | None = None) -> Callable[[dict], dict]:
    """
    Architecture node: runs the ArchitectureAgent to generate design specs and API contracts.
    Receives full state dict, returns only changed fields as dict.
    """
    model, max_tokens = _model_for("architecture", provider, model), settings.arch_max_tokens
    retries, backoff = settings.default_retries, settings.default_backoff

    def architecture_node(state: dict) -> dict:
        logger.info("[GraphNode] Running ArchitectureAgent...")
        agent = ArchitectureAgent(
            provider=provider,
            model=model,
            max_tokens=max_tokens,
            retries=retries,
            backoff=backoff,
            temperature=0.0,
        )
        return agent.run(state)

    return architecture_node


def make_planner_node(provider: BaseLLMProvider | str, model: str | None = None) -> Callable[[dict], dict]:
    """
    Planner node: runs the PlannerAgent to decompose the design into prioritized files and tasks.
    Receives full state dict, returns only changed fields as dict.
    """
    model, max_tokens = _model_for("planner", provider, model), settings.planner_max_tokens
    retries, backoff = settings.default_retries, settings.default_backoff

    def planner_node(state: dict) -> dict:
        logger.info("[GraphNode] Running PlannerAgent...")
        agent = PlannerAgent(
            provider=provider,
            model=model,
            max_tokens=max_tokens,
            retries=retries,
            backoff=backoff,
            temperature=0.0,
        )
        return agent.run(state)

    return planner_node


def _make_coding_node(
    agent_cls: type[BaseAgent], provider: BaseLLMProvider | str, model: str, max_tokens: int, workspace: Workspace,
) -> Callable[[dict], dict]:
    """A coding agent node: runs *agent_cls* with *model*, writing its files through *workspace*."""
    retries, backoff = settings.default_retries, settings.default_backoff

    def coding_node(state: dict) -> dict:
        logger.info("[GraphNode] Running %s...", agent_cls.__name__)
        agent = agent_cls(
            provider=provider,
            model=model,
            max_tokens=max_tokens,
            retries=retries,
            backoff=backoff,
            temperature=0.2,
            workspace=workspace,
        )
        return agent.run(state)

    return coding_node


def make_database_node(
    provider: BaseLLMProvider | str, workspace: Workspace, model: str | None = None,
) -> Callable[[dict], dict]:
    """Database node: runs the DatabaseAgent to generate SQL and schema structures."""
    model = _model_for("database", provider, model)
    return _make_coding_node(DatabaseAgent, provider, model, settings.db_max_tokens, workspace)


def make_backend_node(
    provider: BaseLLMProvider | str, workspace: Workspace, model: str | None = None,
) -> Callable[[dict], dict]:
    """Backend node: runs the BackendAgent to generate backend endpoint logic."""
    model = _model_for("backend", provider, model)
    return _make_coding_node(BackendAgent, provider, model, settings.be_max_tokens, workspace)


def make_frontend_node(
    provider: BaseLLMProvider | str, workspace: Workspace, model: str | None = None,
) -> Callable[[dict], dict]:
    """Frontend node: runs the FrontendAgent to generate user interface components and styling."""
    model = _model_for("frontend", provider, model)
    return _make_coding_node(FrontendAgent, provider, model, settings.fe_max_tokens, workspace)


def make_test_node(
    provider: BaseLLMProvider | str, workspace: Workspace, model: str | None = None,
) -> Callable[[dict], dict]:
    """
    Test node: runs the TestAgent in the fan-out after the Planner, writing
    Acceptance scenarios from the requirements, API contracts and Entity
    Contract (never the code), checked by the contract validator. Writes them
    to the acceptance-tests folder in *workspace*'s output.
    """
    model = model or settings.agent_llm("test").model
    retries, backoff = settings.default_retries, settings.default_backoff

    def test_node(state: dict) -> dict:
        logger.info("[GraphNode] Running TestAgent (Acceptance scenarios)...")
        agent = TestAgent(
            provider=provider,
            model=model,
            max_tokens=settings.default_max_tokens or 8192,
            retries=retries,
            backoff=backoff if backoff is not None else 2.0,
            temperature=0.0,
            workspace=workspace,
        )
        return agent.run(state)

    return test_node


def make_integration_node(
    provider: BaseLLMProvider | str, workspace: Workspace, model: str | None = None,
) -> Callable[[dict], dict]:
    """
    Integration node: runs the IntegrationAgent's static checks over everything
    the coding agents generated, repairs error findings through *workspace*, and
    records the verdict in state.static_checks. Error-level findings flow into
    the state error list. Returns only changed fields as dict.
    """
    model = _model_for("integration", provider, model)
    retries, backoff = settings.default_retries, settings.default_backoff

    def integration_node(state: dict) -> dict:
        logger.info("[GraphNode] Running IntegrationAgent (static checks)...")
        agent = IntegrationAgent(
            provider=provider,
            model=model,
            retries=retries,
            backoff=backoff,
            workspace=workspace,
        )
        return agent.run(state)

    return integration_node


def make_docs_node(
    provider: BaseLLMProvider | str, workspace: Workspace, model: str | None = None,
) -> Callable[[dict], dict]:
    """
    Docs node: runs the DocsAgent after Integration, writing the README from
    the final, repaired files through *workspace* with the backend coding prompt.
    """
    model = _model_for("docs", provider, model)
    return _make_coding_node(DocsAgent, provider, model, settings.be_max_tokens, workspace)


def make_runtime_node(
    workspace: Workspace,
    runner: "AppRunner | None" = None,
    mode: str | None = None,
    startup_timeout: float | None = None,
    browser_probe: "BrowserProbe | None" = None,
    triage_provider: BaseLLMProvider | str | None = None,
    triage_model: str | None = None,
    repair_provider: BaseLLMProvider | str | None = None,
    repair_model: str | None = None,
    test_provider: BaseLLMProvider | str | None = None,
    test_model: str | None = None,
) -> Callable[[dict], dict]:
    """
    Runtime verification node: starts the generated app through *runner*
    (default: the production app runner for RUNTIME_VERIFICATION), runs the
    Smoke checks and Acceptance scenarios against it (the browser check through
    *browser_probe*; default: headless Chromium on the host) and records the
    runtime result in state.runtime.

    With a *repair_provider* (the Integration agent's), each failure goes to
    Failure triage on *triage_provider* (none: every failure counts as `code`),
    the `code` ones to Integration's repair-by-owner path and the `scenario`
    ones to the Test agent on *test_provider* (none: the scenario cannot be
    fixed and is dropped), for up to 3 rounds. Fixed or dropped scenarios are
    re-written to the acceptance-tests folder. The runner is always stopped.
    Never fails the run.
    """
    import backend.core.runtime
    from backend.core.runtime import verify_runtime

    def default_app_runner() -> "AppRunner":  # looked up per call, so tests can swap the factory
        return backend.core.runtime.default_app_runner()

    mode = mode or settings.runtime_verification
    startup_timeout = settings.runtime_startup_timeout if startup_timeout is None else startup_timeout

    def repairer() -> "RuntimeRepairer | None":
        """The runtime repairer, or None (no repair) when there is no repair provider
        or it cannot be built: verification still runs and reports."""
        if repair_provider is None or mode == "off":
            return None
        try:
            return _build_repairer()
        except Exception as exc:
            logger.warning("[GraphNode] Runtime repair is unavailable: %s", exc)
            return None

    def _build_repairer() -> "RuntimeRepairer":
        from backend.agents.triage import RuntimeRepairer, TriageAgent
        retries, backoff = settings.default_retries, settings.default_backoff
        integration = IntegrationAgent(
            provider=repair_provider, model=_model_for("integration", repair_provider, repair_model),
            retries=retries, backoff=backoff if backoff is not None else 2.0, workspace=workspace,
        )
        triage = None
        if triage_provider is not None:
            triage = TriageAgent(
                provider=triage_provider, model=_model_for("triage", triage_provider, triage_model),
                retries=retries, backoff=backoff if backoff is not None else 2.0,
                temperature=0.0, workspace=workspace,
            )
        test = None
        if test_provider is not None:
            test = TestAgent(
                provider=test_provider, model=_model_for("test", test_provider, test_model),
                max_tokens=settings.default_max_tokens or 8192,
                retries=retries, backoff=backoff if backoff is not None else 2.0,
                temperature=0.0, workspace=workspace,
            )
        return RuntimeRepairer(integration, triage, test)

    def runtime_node(state: dict) -> dict:
        logger.info("[GraphNode] Running Runtime verification (mode=%s)...", mode)
        app_runner = runner
        try:
            ps = _state_from_dict(state)
            before = ps.model_copy(deep=True)
            if ps.status == ProjectStatus.FAILED:
                ps.runtime = RuntimeResult(verdict=RuntimeVerdict.SKIPPED, skip_reason=RUN_ALREADY_FAILED)
                logger.info("[GraphNode] Runtime verdict: skipped (%s)", RUN_ALREADY_FAILED)
                return diff_state(before, ps)
            if app_runner is None:
                app_runner = default_app_runner()
            ps.runtime = verify_runtime(
                ps, workspace, app_runner, mode=mode, startup_timeout=startup_timeout,
                browser_probe=browser_probe, repairer=repairer(),
            )
            if (ps.acceptance_scenarios != before.acceptance_scenarios
                    or ps.dropped_scenarios != before.dropped_scenarios):
                write_acceptance_tests(ps, workspace)   # scenarios fixed or dropped by runtime repair
            verdict = ps.runtime.verdict.value
            if verdict == "failed":
                failures = [f"{c.check}: {c.message}" for c in ps.runtime.smoke_checks if c.status.value == "failed"]
                failures += [f"scenario '{r.scenario}' step {r.failure.step}: {'; '.join(r.failure.reasons)}"
                             for r in ps.runtime.scenario_results if r.failure is not None]
                ps.log_error("runtime", "; ".join(failures))
            logger.info("[GraphNode] Runtime verdict: %s%s", verdict,
                        f" ({ps.runtime.skip_reason})" if verdict == "skipped" else "")
            return diff_state(before, ps)
        except Exception as exc:  # the node never fails the run
            logger.exception("[GraphNode] Runtime verification node failed unexpectedly")
            reason = f"{type(exc).__name__}: {exc}"
            if app_runner is None:
                result = RuntimeResult(verdict=RuntimeVerdict.SKIPPED,
                                       skip_reason=f"no app runner could be built: {reason}")
            else:
                result = RuntimeResult(verdict=RuntimeVerdict.FAILED, skip_reason="", smoke_checks=[
                    SmokeCheckResult(check="runtime", status=SmokeCheckStatus.FAILED,
                                     message=f"Runtime verification failed: {reason}"),
                ])
            return {
                "runtime": result.model_dump(mode="json"),
                "errors": [{"agent": "runtime", "message": f"Runtime verification failed: {reason}",
                            "ts": datetime.now(timezone.utc).isoformat()}],
            }

    return runtime_node


def make_finalize_node(workspace: Workspace) -> Callable[[dict], dict]:
    """
    Finalize node: sets the final status (completed or completed_with_failures,
    from the static and runtime verdicts), then persists the run summary and
    complete static-check findings report next to the generated project in
    *workspace*. Never fails the run.
    """
    from backend.agents.utils import write_run_summary, write_runtime_report, write_static_checks_report

    def finalize_node(state: dict) -> dict:
        logger.info("[GraphNode] Finalizing — writing run summary...")
        ps = _state_from_dict(state)
        if ps.status != ProjectStatus.FAILED:  # a stage that failed the run keeps that status
            ps.status = final_status(ps.static_checks.verdict, runtime_verdict=ps.runtime.verdict)

        report_path = write_static_checks_report(ps, workspace)
        runtime_report_path = write_runtime_report(ps, workspace)
        path = write_run_summary(
            ps, static_report_path=report_path, workspace=workspace, runtime_report_path=runtime_report_path,
        )
        logger.info("[GraphNode] Static findings report written: %s", report_path or "(skipped)")
        logger.info("[GraphNode] Runtime report written: %s", runtime_report_path or "(skipped)")
        logger.info("[GraphNode] Run summary written: %s", path or "(skipped)")
        return {"status": ps.status.value}

    return finalize_node
