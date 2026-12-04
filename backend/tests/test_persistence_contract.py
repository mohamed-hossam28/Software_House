"""Seam 1 — the persistence contract is a pure function of the database tech string."""

import os
import subprocess
import sys

import pytest

from backend.core.state import DB_ORM_MAP, PersistenceContract, UnknownDatabaseError, build_persistence_contract


@pytest.mark.parametrize(
    ("database_tech", "orm"),
    [
        ("PostgreSQL 16", "SQLAlchemy"),
        ("MySQL 8", "SQLAlchemy"),
        ("SQLite 3", "SQLAlchemy"),
        ("MongoDB 7", "Beanie"),  # unchanged by dropping Alembic
        # Strings the resolver / LLM actually produce for known databases.
        ("Supabase (PostgreSQL)", "SQLAlchemy"),
        ("PostgreSQL with SQLAlchemy (Alembic)", "SQLAlchemy"),
        ("sqlite", "SQLAlchemy"),
    ],
)
def test_every_supported_database_creates_its_schema_by_running_the_connection_module(database_tech, orm):
    contract = build_persistence_contract(database_tech)

    assert contract.orm == orm
    assert contract.migrations_tool is None
    assert contract.db_url_env_var == "DATABASE_URL"
    assert contract.connection_module == "db/session.py"
    assert contract.init_command == "python -m db.session"


@pytest.mark.parametrize(
    ("database_tech", "database", "orm", "sql_dialect"),
    [
        ("PostgreSQL 16", "PostgreSQL", "SQLAlchemy", "postgres"),
        ("Supabase (PostgreSQL)", "PostgreSQL", "SQLAlchemy", "postgres"),
        ("MySQL 8", "MySQL", "SQLAlchemy", "mysql"),
        ("sqlite", "SQLite", "SQLAlchemy", "sqlite"),
        ("MongoDB 7", "MongoDB", "Beanie", None),
    ],
)
def test_contract_carries_the_database_tooling_for_each_supported_database(database_tech, database, orm, sql_dialect):
    contract = build_persistence_contract(database_tech)

    assert contract.database == database
    assert contract.orm == orm
    assert contract.sql_dialect == sql_dialect
    assert contract.model_dir == "app/models/"
    assert contract.migration_dir == ""   # Alembic is gone: no migration files are planned


@pytest.mark.parametrize("database_tech", list(DB_ORM_MAP))
def test_no_persistence_contract_names_alembic(database_tech):
    assert "alembic" not in build_persistence_contract(database_tech).model_dump_json().lower()


@pytest.mark.parametrize("database_tech", ["Apache Cassandra", "AWS DynamoDB"])
def test_unknown_database_raises_instead_of_falling_back_to_sqlite(database_tech):
    with pytest.raises(UnknownDatabaseError, match=database_tech):
        build_persistence_contract(database_tech)


def test_contract_has_exactly_the_ten_fields():
    contract = build_persistence_contract("PostgreSQL 16")

    assert set(contract.model_dump()) == {
        "database",
        "orm",
        "sql_dialect",
        "model_dir",
        "migration_dir",
        "migrations_tool",
        "db_url_env_var",
        "connection_module",
        "init_command",
        "default_url",
    }


def test_env_example_declares_the_canonical_db_url_variable():
    from backend.core.state import build_env_example

    env = build_env_example(build_persistence_contract("PostgreSQL 16"))

    assignments = [line for line in env.splitlines() if line and not line.startswith("#")]
    assert assignments == ["DATABASE_URL=postgresql://app:change-me@localhost:5432/app"]


@pytest.mark.parametrize(
    ("database_tech", "url_scheme"),
    [
        ("PostgreSQL 16", "postgresql://"),
        ("SQLite 3", "sqlite:///"),
        ("MongoDB 7", "mongodb://"),
        ("MySQL 8", "mysql+pymysql://"),
    ],
)
def test_env_example_matches_the_contracts_database(database_tech, url_scheme):
    from backend.core.state import build_env_example

    env = build_env_example(build_persistence_contract(database_tech))

    assignments = [line for line in env.splitlines() if line and not line.startswith("#")]
    assert len(assignments) == 1
    variable, url = assignments[0].split("=", 1)
    assert variable == "DATABASE_URL"
    assert url.startswith(url_scheme)


# ── Connection module synthesizer (ticket #14) ────────────────────────────────

def _exec_module(source: str, monkeypatch, database_url: str, backend_root) -> dict:
    monkeypatch.setenv("DATABASE_URL", database_url)
    namespace: dict = {"__name__": "db.session", "__file__": str(backend_root / "db" / "session.py")}
    exec(compile(source, "db/session.py", "exec"), namespace)
    return namespace


def test_connection_module_session_dependency_yields_a_working_session(monkeypatch, tmp_path):
    from sqlalchemy import text

    from backend.core.state import build_connection_module

    source = build_connection_module(build_persistence_contract("SQLite 3"), model_modules=[])
    module = _exec_module(source, monkeypatch, "sqlite://", tmp_path)

    sessions = module["get_db"]()
    db = next(sessions)
    assert db.execute(text("SELECT 1")).scalar() == 1
    sessions.close()  # dependency teardown runs the finally block
    assert {"engine", "SessionLocal", "get_db"} <= module.keys()


@pytest.mark.parametrize("database_tech", ["PostgreSQL 16", "MySQL 8", "SQLite 3"])
def test_connection_module_hardcodes_no_url_but_the_contracts_default(database_tech):
    from backend.core.state import build_connection_module

    contract = build_persistence_contract(database_tech)
    source = build_connection_module(contract, model_modules=["models.todo"])

    assert "DATABASE_URL" in source
    remainder = source.replace(contract.default_url, "")
    for leaked in ("://", "localhost", "127.0.0.1", "@", "password", "change-me"):
        assert leaked not in remainder


@pytest.mark.parametrize("database_tech", list(DB_ORM_MAP))
def test_contract_default_url_is_the_env_example_url(database_tech):
    from backend.core.state import build_env_example

    contract = build_persistence_contract(database_tech)

    assert f"DATABASE_URL={contract.default_url}" in build_env_example(contract).splitlines()


# ── Connection module: .env loading and the URL fallback (ticket #50) ─────────

@pytest.mark.parametrize("database_tech", list(DB_ORM_MAP))
def test_connection_module_marks_the_default_url_as_a_local_dev_placeholder(database_tech):
    from backend.core.state import build_connection_module

    contract = build_persistence_contract(database_tech)
    source = build_connection_module(contract, model_modules=["models.todo"])

    fallback = next(line for line in source.splitlines() if contract.default_url in line)
    assert "# placeholder default for local dev; set DATABASE_URL in production" in fallback


#: Prints the URL the connection module resolved, from the backend root.
_PRINT_URL = "import db.session as s; print(s.DATABASE_URL)"


def _backend_root(tmp_path, database_tech: str):
    """Lay out a backend root holding only the synthesized connection module."""
    from backend.core.state import build_connection_module

    contract = build_persistence_contract(database_tech)
    module_path = tmp_path / contract.connection_module
    module_path.parent.mkdir(parents=True)
    (module_path.parent / "__init__.py").write_text("")
    module_path.write_text(build_connection_module(contract, model_modules=[]), encoding="utf-8")
    return contract


def _resolved_url(cwd, env_overrides: dict, block_dotenv: bool = False) -> str:
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    env.update(env_overrides)
    probe = _PRINT_URL
    if block_dotenv:
        probe = "import sys; sys.modules['dotenv'] = None; " + probe
    result = subprocess.run([sys.executable, "-c", probe], cwd=cwd, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_connection_module_falls_back_to_the_contracts_default_url(tmp_path):
    # SQLite only: the other databases' drivers are not installed in the suite.
    contract = _backend_root(tmp_path, "SQLite 3")

    assert _resolved_url(tmp_path, {}) == contract.default_url


def test_connection_module_loads_database_url_from_the_backend_env_file(tmp_path):
    pytest.importorskip("dotenv")
    _backend_root(tmp_path, "SQLite 3")
    (tmp_path / ".env").write_text("DATABASE_URL=sqlite:///./from-dotenv.db\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    # Run from another directory: the .env beside the backend root is still found.
    env = {"PYTHONPATH": str(tmp_path)}
    assert _resolved_url(elsewhere, env) == "sqlite:///./from-dotenv.db"


def test_explicit_database_url_wins_over_the_env_file_and_the_default(tmp_path):
    _backend_root(tmp_path, "SQLite 3")
    (tmp_path / ".env").write_text("DATABASE_URL=sqlite:///./from-dotenv.db\n", encoding="utf-8")

    assert _resolved_url(tmp_path, {"DATABASE_URL": "sqlite:///./explicit.db"}) == "sqlite:///./explicit.db"


def test_connection_module_imports_without_python_dotenv(tmp_path):
    contract = _backend_root(tmp_path, "SQLite 3")
    (tmp_path / ".env").write_text("DATABASE_URL=sqlite:///./from-dotenv.db\n", encoding="utf-8")

    assert _resolved_url(tmp_path, {}, block_dotenv=True) == contract.default_url


def test_mongodb_connection_module_falls_back_to_the_contracts_default_url(tmp_path):
    pytest.importorskip("motor")
    contract = _backend_root(tmp_path, "MongoDB 7")

    assert _resolved_url(tmp_path, {}) == contract.default_url


#: Minimal SQLAlchemy model module, shared with the end-to-end suite.
TODO_MODEL_SOURCE = '''
from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class TodoItem(Base):
    __tablename__ = "todo_items"
    id = Column(Integer, primary_key=True)
    title = Column(String)
'''


def _run_init_command(tmp_path, database_tech: str) -> list[str]:
    """Lay out a backend root, run the contract's init command, return the created tables.

    No database server runs in the test suite, so DATABASE_URL points at a
    SQLite file for every SQL database: the connection module generated from
    the PostgreSQL / MySQL contract is the same SQLAlchemy module, and the init
    command is what is under test.
    """
    import shlex

    from sqlalchemy import create_engine, inspect

    from backend.core.state import build_connection_module

    contract = build_persistence_contract(database_tech)
    module_path = tmp_path / contract.connection_module
    module_path.parent.mkdir(parents=True)
    (module_path.parent / "__init__.py").write_text("")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "__init__.py").write_text("")
    (tmp_path / "models" / "todo.py").write_text(TODO_MODEL_SOURCE)
    module_path.write_text(
        build_connection_module(contract, model_modules=["models.todo"]),
        encoding="utf-8",
    )
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    env = {**os.environ, "DATABASE_URL": url}

    program, *args = shlex.split(contract.init_command)
    assert program == "python"
    subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, check=True)

    return inspect(create_engine(url)).get_table_names()


@pytest.mark.parametrize("database_tech", ["SQLite 3", "PostgreSQL 16", "MySQL 8"])
def test_sql_database_init_command_creates_the_model_tables(tmp_path, database_tech):
    assert _run_init_command(tmp_path, database_tech) == ["todo_items"]


def test_mongodb_connection_module_uses_motor_not_sqlalchemy():
    import ast

    from backend.core.state import build_connection_module

    source = build_connection_module(build_persistence_contract("MongoDB 7"), model_modules=[])
    tree = ast.parse(source)

    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    defined = {t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets
               if isinstance(t, ast.Name)}
    defined |= {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "motor.motor_asyncio" in imported
    assert not any(m.startswith("sqlalchemy") for m in imported if m)
    assert {"engine", "SessionLocal", "get_db"} <= defined
    assert "DATABASE_URL" in source


# ── Contract rendering + persistence mandate (ticket #16) ─────────────────────

def test_rendered_contract_carries_every_value_downstream_agents_must_agree_on():
    from backend.core.state import render_persistence_contract

    rendered = render_persistence_contract(build_persistence_contract("PostgreSQL 16"))

    for value in ("SQLAlchemy", "DATABASE_URL", "db/session.py",
                  "from db.session import engine, SessionLocal, get_db", "python -m db.session"):
        assert value in rendered
    assert "alembic" not in rendered.lower()


def test_rendered_contract_describes_the_env_file_and_default_url_fallback():
    from backend.core.state import render_persistence_contract

    rendered = render_persistence_contract(build_persistence_contract("PostgreSQL 16"))

    assert "read from the environment only" not in rendered
    assert ".env" in rendered
    assert "default URL" in rendered
    assert "never read DATABASE_URL" in rendered


def _planner_prompt(tier: str, database_tech: str) -> str:
    from backend.agents.planner import PlannerAgent
    from backend.core.state import ArchData, ProjectState
    from backend.tests.fixtures.scripted_llm import scripted_planner

    state = ProjectState(project_id="tier", project_name="Tier")
    state.architecture = ArchData(
        tech_stack={"backend": "FastAPI (Python 3.12)", "database": database_tech},
        persistence_contract=build_persistence_contract(database_tech),
        complexity_tier=tier,
    )
    fake = scripted_planner()
    PlannerAgent(provider=fake).run(state)
    return fake.requests[-1].user_message


@pytest.mark.parametrize("tier", ["MINIMAL", "STANDARD", "ENTERPRISE"])
def test_every_complexity_tier_carries_the_persistence_mandate(tier):
    from backend.agents.architecture import _complexity_block
    from backend.core.state import persistence_mandate

    mandate = persistence_mandate(tier)

    assert mandate in _planner_prompt(tier, "SQLite 3")
    assert mandate in _complexity_block(tier)


def test_minimal_tier_still_requires_a_real_database():
    from backend.core.state import persistence_mandate

    assert "small real database" in persistence_mandate("MINIMAL")
