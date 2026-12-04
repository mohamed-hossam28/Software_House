"""
agents/docs.py
──────────────
Docs Agent — writes the project README after Integration, from the FINAL
files (the coding agents' output with every Integration repair applied), so
the README documents the code that actually ships: its routes, health values
and run steps.

It hands one request to the backend Coding agent's single-file path (the
backend profile's system prompt, the backend reply schema, and the loop's
write guard + record step). Only the request body differs: instead of planned
contracts it carries the content of every final file.

The run steps are not left to the LLM: after it writes the README, a "Run the
app" section built from a fixed template (run_steps_section) is put after the
README's intro, replacing any run section the LLM wrote. It tells the user how
to create a venv in backend/, install every requirements file into it, copy
.env.example when there is one, and start the app with uvicorn, on Windows and
on macOS/Linux.
"""
from __future__ import annotations

import logging
import re

from backend.agents.backend import BACKEND_PROFILE
from backend.agents.base import BaseAgent
from backend.agents.coding_loop import CodingAgent, request_header
from backend.core.state import ArchData, FileManifest, ProjectState

logger = logging.getLogger(__name__)

README_PATH = "output/README.md"
README_TASK_ID = "docs-readme"
README_PURPOSE = (
    "Project README: what the project does, its features, the API it exposes, its "
    "configuration and project layout. The run steps (venv, install, start) are added "
    "by the pipeline in a \"Run the app\" section: do not write install or run steps."
)

#: Where the backend lives in the output, and the app's default local URL.
BACKEND_ROOT = "output/backend"
APP_URL = "http://127.0.0.1:8000/"
RUN_TITLE = "Run the app"
RUN_HEADING = f"## {RUN_TITLE}"

_PYTHON_RE = re.compile(r"Python\s*(3\.\d+)", re.IGNORECASE)
_REQUIREMENTS_RE = re.compile(r"^requirements[\w.-]*\.txt$")
FENCE = "`" * 3


def final_files(ps: ProjectState) -> dict[str, str]:
    """Every generated file's final content (Integration repairs applied), README excluded, by path."""
    files = ps.generated_code.all_files()
    files.pop(README_PATH, None)
    return dict(sorted(files.items()))


def run_steps_section(files: dict[str, str], tech_stack: dict[str, str]) -> str:
    """The README's "Run the app" section: venv, install, start, for Windows and macOS/Linux."""
    match = None
    for value in (tech_stack or {}).values():
        match = _PYTHON_RE.search(str(value))
        if match:
            break
    python = f"Python {match.group(1)}" if match else "Python 3"

    prefix = BACKEND_ROOT + "/"
    backend = {path[len(prefix):] for path in files if path.startswith(prefix)}
    requirements = sorted(path for path in backend if _REQUIREMENTS_RE.match(path))
    installs = [f"pip install -r {r}" for r in requirements] or ["pip install fastapi uvicorn"]
    has_env = ".env.example" in backend

    def block(shell: str, activate: str, copy_env: str) -> str:
        lines = ["cd backend", "python -m venv .venv", activate, *installs]
        if has_env:
            lines.append(copy_env)
        lines.append("uvicorn main:app")
        return f"{FENCE}{shell}\n" + "\n".join(lines) + f"\n{FENCE}"

    parts = [
        RUN_HEADING,
        "",
        f"You need {python} or newer. Run these from the project folder (the one holding "
        "`backend/`). They create a virtual environment in `backend/.venv`, install the "
        "dependencies into it, and start the app.",
        "",
        "**Windows (PowerShell)**",
        "",
        block("powershell", r".venv\Scripts\Activate.ps1", "Copy-Item .env.example .env"),
        "",
        "If PowerShell refuses to run the activate script, run "
        "`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.",
        "",
        "**macOS / Linux**",
        "",
        block("bash", "source .venv/bin/activate", "cp .env.example .env"),
        "",
    ]
    if has_env:
        parts += ["Copying `.env.example` to `.env` gives the app its default settings; "
                  "edit `.env` to change them.", ""]
    parts += [
        f"Then open <{APP_URL}> in your browser: the backend serves the frontend there. "
        "Stop the app with `Ctrl+C`. Next time, only activate the venv and run "
        "`uvicorn main:app` from `backend/`.",
        "",
    ]
    return "\n".join(parts)


#: `## ` section titles that hold install or run steps; the LLM's are dropped so the
#: fixed run section is the only one.
_RUN_TITLES = re.compile(
    r"^(run|running|run the app|running the app|run locally|install|installation|"
    r"install dependencies|setup|set up|getting started|quick ?start|prerequisites|"
    r"requirements)\b",
    re.IGNORECASE,
)


def with_run_section(readme: str, section: str) -> str:
    """*readme* with *section* after its intro (before the first `## ` heading),
    replacing any install or run section already there."""
    for title in re.findall(r"^## +(.+?)\s*$", readme, re.MULTILINE):
        if _RUN_TITLES.match(title):
            readme = _without_section(readme, f"## {title}")
    match = re.search(r"^## ", readme, re.MULTILINE)
    if match is None:
        return readme.rstrip() + "\n\n" + section.strip() + "\n"
    head, tail = readme[:match.start()], readme[match.start():]
    return head.rstrip() + "\n\n" + section.strip() + "\n\n" + tail


def _without_section(readme: str, heading: str) -> str:
    """*readme* without the `## ` section titled *heading* (up to the next `## ` heading)."""
    pattern = re.compile(rf"^{re.escape(heading)}\s*$.*?(?=^## |\Z)", re.MULTILINE | re.DOTALL)
    return pattern.sub("", readme)


def build_readme_request(arch: ArchData, files: dict[str, str]) -> str:
    """The README's coding request: header, tech stack, the final files' content, reply format."""
    stack = getattr(arch, "tech_stack", None) or {}
    tech = "\n".join(f"  {k}: {v}" for k, v in stack.items()) or "  (none)"
    blocks = "\n\n".join(f"### `{path}`\n{FENCE}\n{code}\n{FENCE}" for path, code in files.items())
    keys = ", ".join(BACKEND_PROFILE.reply_keys)
    parts = [
        "## Tech Stack\n" + tech,
        "## File to Generate\n"
        f"- **File Path**: `{README_PATH}`\n"
        f"- **Purpose**: {README_PURPOSE}",
        "## README Rules (MUST follow)\n"
        "The README documents the code below EXACTLY as written — never the plan, never "
        "assumptions. Route paths and prefixes, response values (e.g. health status "
        "strings), environment variables and ports must match these files character for "
        "character. Do not write install or run steps (venv, pip, uvicorn): a "
        f"\"{RUN_TITLE}\" section with them is added after your intro. Never tell the "
        "reader to open index.html directly or use `python -m http.server`: the backend "
        "serves the frontend at /.",
        "## Final Project Files\n" + (blocks or "(no files were generated)"),
        "---\n"
        f"Write the complete Markdown for `{README_PATH}` in the \"code\" key.\n"
        f"Respond with a single valid JSON object with keys: {keys}. "
        f"No prose outside the JSON.\n{FENCE}json\n",
    ]
    return request_header([README_PATH]) + "\n\n".join(parts)


class DocsAgent(BaseAgent):
    """Writes the README from the final, repaired files, through the backend Coding agent,
    then adds the fixed run steps."""

    @property
    def system_prompt(self) -> str:
        return "You are the Docs agent: you write the project README from the final files."

    def _work(self, ps: ProjectState) -> None:
        ps.code_manifest.files[README_PATH] = FileManifest(
            agent=BACKEND_PROFILE.agent, task_id=README_TASK_ID,
            filepath=README_PATH, purpose=README_PURPOSE,
        )
        files = final_files(ps)
        request = build_readme_request(ps.architecture, files)
        if not CodingAgent.sharing(self, BACKEND_PROFILE).code_request(ps, README_PATH, request):
            return
        readme = ps.generated_code.all_files().get(README_PATH, "")
        section = run_steps_section(files, getattr(ps.architecture, "tech_stack", None) or {})
        written = self.workspace.write(README_PATH, with_run_section(readme, section))
        if written is None:
            logger.warning("[%s] adding the run steps to %s was refused", self.name, README_PATH)
            return
        ps.record_repaired(README_PATH, written)
