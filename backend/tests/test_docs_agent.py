"""
Docs agent: the README always carries complete, fixed run steps for the user —
create a venv in backend/, install the requirements into it, start the app —
written from a template in code, not left to the LLM.

Seams: agents.docs.run_steps_section / with_run_section, and DocsAgent.run(state)
with a scripted provider.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.agents.docs import README_PATH, DocsAgent, run_steps_section, with_run_section
from backend.core.state import ArchData, ProjectState

from backend.tests.test_repair_loop import FakeRepairProvider

BACKEND_FILES = {
    "output/backend/main.py": "from fastapi import FastAPI\napp = FastAPI()\n",
    "output/backend/requirements.txt": "fastapi\nuvicorn\n",
    "output/backend/.env.example": "DATABASE_URL=sqlite:///./app.db\n",
}
STACK = {"backend": "FastAPI (Python 3.12)", "database": "SQLite 3"}


class TestRunStepsSection:
    def test_has_every_step_for_windows_and_unix(self):
        section = run_steps_section(BACKEND_FILES, STACK)
        assert section.startswith("## Run the app")
        for step in (
            "cd backend",
            "python -m venv .venv",
            r".venv\Scripts\Activate.ps1",
            "source .venv/bin/activate",
            "pip install -r requirements.txt",
            "uvicorn main:app",
            "http://127.0.0.1:8000/",
        ):
            assert step in section, step

    def test_names_the_python_version_from_the_stack(self):
        assert "Python 3.12" in run_steps_section(BACKEND_FILES, STACK)

    def test_copies_the_env_example_only_when_there_is_one(self):
        assert "cp .env.example .env" in run_steps_section(BACKEND_FILES, STACK)
        assert "Copy-Item .env.example .env" in run_steps_section(BACKEND_FILES, STACK)
        files = {k: v for k, v in BACKEND_FILES.items() if not k.endswith(".env.example")}
        assert ".env.example" not in run_steps_section(files, STACK)

    def test_installs_every_requirements_file(self):
        files = {**BACKEND_FILES, "output/backend/requirements-dev.txt": "pytest\n"}
        section = run_steps_section(files, STACK)
        assert "pip install -r requirements.txt" in section
        assert "pip install -r requirements-dev.txt" in section


class TestWithRunSection:
    SECTION = "## Run the app\n\nsteps\n"

    def test_goes_after_the_intro_before_the_first_section(self):
        readme = "# App\n\nIntro text.\n\n## Features\n\n- a\n"
        out = with_run_section(readme, self.SECTION)
        assert out.index("Intro text.") < out.index("## Run the app") < out.index("## Features")

    def test_replaces_a_run_section_the_llm_wrote(self):
        readme = "# App\n\nIntro.\n\n## Run the app\n\nold steps\n\n## API\n\nx\n"
        out = with_run_section(readme, self.SECTION)
        assert "old steps" not in out and out.count("## Run the app") == 1 and "## API" in out

    def test_appended_when_there_are_no_sections(self):
        out = with_run_section("# App\n\nIntro.\n", self.SECTION)
        assert out.rstrip().endswith("steps")


def docs_state() -> ProjectState:
    ps = ProjectState(project_id="d", project_name="d")
    ps.architecture = ArchData(tech_stack=STACK)
    ps.generated_code.backend.update(BACKEND_FILES)
    return ps


class TestDocsAgent:
    LLM_README = "# Todo App\n\nA todo app.\n\n## API\n\n| GET | /todos |\n"

    def test_written_readme_has_the_run_steps(self, workspace):
        ps = docs_state()
        reply = json.dumps({"code": self.LLM_README, "classes": [], "functions": []})
        provider = FakeRepairProvider([reply])

        DocsAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        readme = ps.generated_code.backend[README_PATH]
        assert "python -m venv .venv" in readme and "## API" in readme
        with open(workspace.abs_path(README_PATH), encoding="utf-8") as fh:
            assert "uvicorn main:app" in fh.read()

    def test_llm_is_told_the_run_steps_are_added_for_it(self, workspace):
        ps = docs_state()
        reply = json.dumps({"code": self.LLM_README, "classes": [], "functions": []})
        provider = FakeRepairProvider([reply])

        DocsAgent(provider=provider, retries=1, workspace=workspace).run(ps)

        _, request = provider.prompts[0]
        assert "do not write" in request.lower() and "run the app" in request.lower()


class TestLlmRunSectionsDropped:
    def test_install_and_run_sections_the_llm_wrote_are_dropped(self):
        readme = (
            "# App\n\nIntro.\n\n## Prerequisites\n\nPython\n\n## Install dependencies\n\npip\n\n"
            "## Configuration\n\nenv\n\n## Run\n\nuvicorn\n\n## API\n\nx\n"
        )
        out = with_run_section(readme, "## Run the app\n\nsteps\n")
        headings = [l for l in out.splitlines() if l.startswith("## ")]
        assert headings == ["## Run the app", "## Configuration", "## API"]
