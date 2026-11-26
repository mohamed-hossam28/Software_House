import os
import sys
from dataclasses import dataclass, field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# Force workspace root on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import default_model_for, settings
from core.state import ProjectState
from core.workspace import Workspace
from graph.nodes import (
    make_requirements_node,
    human_clarifying_questions_node,
    make_architecture_node,
    make_planner_node,
    make_database_node,
    make_backend_node,
    make_frontend_node,
    make_test_node,
    make_integration_node,
    make_docs_node,
    make_finalize_node,
    make_runtime_node,
)
from graph.edges import route_after_requirements
from providers.llm.base import BaseLLMProvider
from core.runtime import AppRunner
from core.runtime.browser import BrowserProbe


@dataclass(frozen=True)
class AgentProviders:
    """
    One LLM provider per agent: a provider instance, or a provider name the
    agent resolves through the LLM factory when it is constructed, plus the
    model each agent sends to it (*models*, by agent name). An agent missing
    from *models* uses its provider's own default model.
    """
    requirements: BaseLLMProvider | str
    architecture: BaseLLMProvider | str
    planner: BaseLLMProvider | str
    database: BaseLLMProvider | str
    backend: BaseLLMProvider | str
    frontend: BaseLLMProvider | str
    test: BaseLLMProvider | str
    integration: BaseLLMProvider | str
    docs: BaseLLMProvider | str
    #: Failure triage's provider; None (hand-built providers) skips the triage
    #: call, so every runtime failure counts as `code`.
    triage: BaseLLMProvider | str | None = None
    models: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_settings(cls) -> "AgentProviders":
        """Each agent's own provider and model, as settings resolve them (LLM per agent)."""
        agents = ("requirements", "architecture", "planner", "database",
                  "backend", "frontend", "test", "integration", "triage", "docs")
        llms = {agent: settings.agent_llm(agent) for agent in agents}
        return cls(
            **{agent: llm.provider for agent, llm in llms.items()},
            models={agent: llm.model for agent, llm in llms.items()},
        )

    def model_for(self, agent: str) -> str | None:
        """
        The model *agent* sends to its provider: its entry in *models*, or else
        its provider's own default — by name for a provider name, and None for
        a provider instance, which then keeps its own default.
        """
        if self.models.get(agent):
            return self.models[agent]
        provider = getattr(self, agent)
        return default_model_for(provider) if isinstance(provider, str) else None


def build_graph(
    providers: AgentProviders | None = None,
    workspace: Workspace | None = None,
    checkpointer=None,
    app_runner: AppRunner | None = None,
    browser_probe: BrowserProbe | None = None,
):
    """
    Build and compile the pipeline graph.

    Every node closes over its agent's provider and the *workspace* generated
    files are written under. Defaults: the providers chosen by settings, the
    real project directory, and an in-memory checkpointer. *app_runner* is the
    app runner Runtime verification starts the generated app with; default: the
    production runner for RUNTIME_VERIFICATION. *browser_probe* loads the app's
    page for the browser Smoke check; default: headless Chromium on the host.
    """
    providers = providers or AgentProviders.from_settings()
    workspace = workspace or Workspace()

    # Define the StateGraph with ProjectState
    workflow = StateGraph(ProjectState)

    # Add Nodes
    workflow.add_node("requirements", make_requirements_node(providers.requirements, providers.model_for("requirements")))
    workflow.add_node("human", human_clarifying_questions_node)
    workflow.add_node("architecture", make_architecture_node(providers.architecture, providers.model_for("architecture")))
    workflow.add_node("planner", make_planner_node(providers.planner, providers.model_for("planner")))
    workflow.add_node("database", make_database_node(providers.database, workspace, providers.model_for("database")))
    workflow.add_node("backend", make_backend_node(providers.backend, workspace, providers.model_for("backend")))
    workflow.add_node("frontend", make_frontend_node(providers.frontend, workspace, providers.model_for("frontend")))
    workflow.add_node("test", make_test_node(providers.test, workspace, providers.model_for("test")))
    workflow.add_node("integration", make_integration_node(providers.integration, workspace, providers.model_for("integration")))
    # Runtime failures go to Failure triage, then to Integration's repair-by-owner path
    # (`code`) or back to the Test agent (`scenario`).
    workflow.add_node("runtime", make_runtime_node(
        workspace, app_runner, browser_probe=browser_probe,
        triage_provider=providers.triage, triage_model=providers.model_for("triage") if providers.triage else None,
        repair_provider=providers.integration, repair_model=providers.model_for("integration"),
        test_provider=providers.test, test_model=providers.model_for("test"),
    ))
    workflow.add_node("docs", make_docs_node(providers.docs, workspace, providers.model_for("docs")))
    workflow.add_node("finalize", make_finalize_node(workspace))

    # Add Edges
    workflow.add_edge(START, "requirements")

    # Route conditionally after requirements node (to human if needed, else to architecture)
    workflow.add_conditional_edges(
        "requirements",
        route_after_requirements,
        {
            "human": "human",
            "architecture": "architecture",
        }
    )

    # Loop back from human clarifying node to requirements for re-evaluation
    workflow.add_edge("human", "requirements")

    # Architecture routes to planner
    workflow.add_edge("architecture", "planner")

    # Planner routes to backend, frontend, and database in parallel
    workflow.add_edge("planner", "backend")
    workflow.add_edge("planner", "frontend")
    workflow.add_edge("planner", "database")
    # The Test agent writes Acceptance scenarios alongside the Coding agents.
    workflow.add_edge("planner", "test")

    # Engineering agents converge into the integration node (static checks),
    # which hands off to docs (writes the README from the final, repaired files),
    # then finalize (persists the run summary next to output/).
    workflow.add_edge("backend", "integration")
    workflow.add_edge("frontend", "integration")
    workflow.add_edge("database", "integration")
    workflow.add_edge("test", "integration")

    # Runtime verification runs the app between Integration and Docs, so the
    # README documents code that has actually run.
    workflow.add_edge("integration", "runtime")
    workflow.add_edge("runtime", "docs")
    workflow.add_edge("docs", "finalize")

    workflow.add_edge("finalize", END)

    # Compile the workflow with a checkpointer to remember context
    return workflow.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


# The default graph `main.py` runs: providers chosen by settings, the real output directory.
graph = build_graph()
