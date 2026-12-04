"""
The Runtime stack: every run builds the one stack Runtime verification's Docker
template can run, a FastAPI backend, a plain HTML/CSS/JavaScript frontend the
backend serves, and SQLite, with no cache, queue, proxy or infra layer.

Run proj for "build expense tracker" came out as Django + React + Celery +
nginx because an assumption read "(e.g., React frontend, Node.js/Express or
Python/Flask/Django backend, SQLite database)" and the architecture LLM added
its own layers; Runtime verification then skipped it.

Seams: TechStackResolver.resolve (requested stack fitted to the runtime, each
substitution recorded as an assumption), merge_tech_stack (the LLM adds no
layer), and the coding agents' fallbacks.
"""
from backend.agents.architecture import TechStackResolver, merge_tech_stack
from backend.core.runtime.docker_templates import SUPPORTED_DATABASE_URLS, template_for
from backend.core.stack import RUNTIME_STACK
from backend.core.state import ArchData, ProjectState, SRSData, build_persistence_contract

EXPECTED = {
    "backend": "FastAPI (Python 3.12)",
    "frontend": "HTML5 + CSS3 + Vanilla JavaScript",
    "database": "SQLite 3",
}


def resolve(raw_prompt: str = "", assumptions: list[str] | None = None, constraints: list[str] | None = None):
    state = ProjectState(project_id="stack", project_name="Stack")
    state.requirements = SRSData(raw_prompt=raw_prompt, assumptions=assumptions or [], constraints=constraints or [])
    return TechStackResolver.resolve(state)


def test_the_runtime_stack_is_fastapi_vanilla_frontend_and_sqlite_only():
    assert RUNTIME_STACK == EXPECTED


def test_a_prompt_naming_no_technology_gets_the_runtime_stack_with_no_assumption():
    resolved = resolve("build expense tracker")
    assert resolved.stack == EXPECTED
    assert resolved.assumptions == []


def test_an_example_list_in_an_assumption_does_not_pick_django():
    # The exact assumption from the expense tracker run.
    resolved = resolve("build expense tracker", assumptions=[
        "The technology stack is chosen by the development team (e.g., React frontend, "
        "Node.js/Express or Python/Flask/Django backend, SQLite database)",
    ])
    assert resolved.stack == EXPECTED


def test_unsupported_requests_are_replaced_or_dropped_and_each_is_recorded():
    resolved = resolve("Build it with Django and React on PostgreSQL, cache with Redis, deploy with Docker.")

    assert resolved.stack == EXPECTED
    assert resolved.assumptions == [
        "Django (Python 3.12) is not supported; using FastAPI (Python 3.12)",
        "React 18 + TypeScript is not supported; using HTML5 + CSS3 + Vanilla JavaScript",
        "PostgreSQL 16 is not supported; using SQLite 3",
        "Redis 7 (cache) is not supported; the app runs without it",
        "Docker + nginx (reverse proxy) (infra) is not supported; the app runs without it",
    ]


def test_supported_requests_are_kept_with_no_assumption():
    resolved = resolve("A FastAPI app with a plain html, css and vanilla JavaScript frontend on SQLite.")
    assert resolved.stack == EXPECTED
    assert resolved.assumptions == []


def test_the_architecture_llm_cannot_add_layers():
    llm_proposed = {
        "api_layer": "Django REST Framework 3.15",
        "background_jobs": "Celery 5.4 with Redis 7",
        "wsgi_server": "Gunicorn 22.x behind nginx",
        "backend": "Django (Python 3.12)",
    }
    assert merge_tech_stack(dict(EXPECTED), llm_proposed) == EXPECTED


def test_the_docker_template_runs_the_runtime_stack():
    assert template_for(RUNTIME_STACK["backend"], backend_has_fastapi_main=False) is not None
    database = build_persistence_contract(RUNTIME_STACK["database"]).database
    assert database.strip().lower() in SUPPORTED_DATABASE_URLS


def test_the_coding_agents_fall_back_to_the_runtime_stack():
    from backend.agents.backend import _backend_tech
    from backend.agents.frontend import _frontend_tech

    assert _backend_tech(ArchData()) == EXPECTED["backend"]
    assert _frontend_tech(ArchData()) == EXPECTED["frontend"]
