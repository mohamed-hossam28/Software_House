"""Durable, single-flight Build runs exposed through FastAPI."""

from __future__ import annotations

import sqlite3
import threading
import uuid
import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from backend.core.state import ProjectState, ProjectStatus
from backend.core.workspace import Workspace
from backend.graph.graph import build_graph


ACTIVE = ("queued", "running", "waiting_for_clarification", "cancelling")
STAGES = ("requirements", "architecture", "planner", "database", "backend", "frontend", "test", "integration", "runtime", "docs", "finalize")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _process_alive(pid: int) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            return bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class StartRequest(BaseModel):
    prompt: str = Field(min_length=1)


class Answer(BaseModel):
    id: str
    answer: str


class AnswersRequest(BaseModel):
    round: int
    answers: list[Answer]


class RunManager:
    def __init__(self, root: Path, graph_factory=build_graph):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "runs.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, prompt TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, stage TEXT, round INTEGER NOT NULL DEFAULT 0, owner_pid INTEGER)")
        if "owner_pid" not in {row["name"] for row in self.db.execute("PRAGMA table_info(runs)")}:
            self.db.execute("ALTER TABLE runs ADD COLUMN owner_pid INTEGER")
        self.db.execute("CREATE TABLE IF NOT EXISTS completed_stages (run_id TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY (run_id, name))")
        generating = self.db.execute("SELECT owner_pid FROM runs WHERE status IN ('queued','running','cancelling')").fetchall()
        if any(row["owner_pid"] and row["owner_pid"] != os.getpid() and _process_alive(row["owner_pid"]) for row in generating):
            raise RuntimeError("A Build run is active in another server process")
        self.db.execute("UPDATE runs SET status='interrupted', updated_at=? WHERE status IN ('queued','running','cancelling') AND (owner_pid IS NULL OR owner_pid != ?)", (_now(), os.getpid()))
        self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active_run ON runs ((1)) WHERE status IN ('queued','running','waiting_for_clarification','cancelling')")
        self.db.commit()
        self.checkpoint_db = sqlite3.connect(self.root / "checkpoints.sqlite3", check_same_thread=False)
        self.checkpointer = SqliteSaver(self.checkpoint_db)
        self.graph_factory = graph_factory
        self.graphs = {}
        self.lock = threading.RLock()

    def _row(self, run_id):
        return self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()

    def _update(self, run_id, **values):
        values["updated_at"] = _now()
        columns = ", ".join(f"{key}=?" for key in values)
        self.db.execute(f"UPDATE runs SET {columns} WHERE run_id=?", (*values.values(), run_id))
        self.db.commit()

    def _graph(self, run_id):
        if run_id not in self.graphs:
            workspace = Workspace(self.root / "workspaces" / run_id)
            workspace.output_dir.mkdir(parents=True, exist_ok=True)
            self.graphs[run_id] = self.graph_factory(workspace=workspace, checkpointer=self.checkpointer)
        return self.graphs[run_id]

    def start(self, prompt):
        prompt = prompt.strip()
        if not prompt:
            raise HTTPException(422, "Prompt cannot be empty")
        with self.lock:
            active = self.db.execute("SELECT run_id FROM runs WHERE status IN ('queued','running','waiting_for_clarification','cancelling') ORDER BY created_at LIMIT 1").fetchone()
            if active:
                return {"run_id": active["run_id"]}
            run_id = str(uuid.uuid4())
            now = _now()
            try:
                self.db.execute("INSERT INTO runs (run_id,prompt,status,created_at,updated_at,owner_pid) VALUES (?,?,?,?,?,?)", (run_id, prompt, "queued", now, now, os.getpid()))
            except sqlite3.IntegrityError:
                active = self.db.execute("SELECT run_id FROM runs WHERE status IN ('queued','running','waiting_for_clarification','cancelling') LIMIT 1").fetchone()
                if active:
                    return {"run_id": active["run_id"]}
                raise
            self.db.commit()
            threading.Thread(target=self._run, args=(run_id, None), daemon=True).start()
            return {"run_id": run_id}

    def _run(self, run_id, answers):
        try:
            graph = self._graph(run_id)
            config = {"configurable": {"thread_id": run_id}}
            row = self._row(run_id)
            if answers is None:
                state = ProjectState(project_id=run_id, project_name="Build")
                state.requirements.raw_prompt = row["prompt"]
                graph_input = state
            else:
                graph_input = Command(resume=answers)
            with self.lock:
                if self._row(run_id)["status"] == "cancelled":
                    return
                self._update(run_id, status="running")
            for event in graph.stream(graph_input, config=config):
                with self.lock:
                    if self._row(run_id)["status"] == "cancelling":
                        self._update(run_id, status="cancelled")
                        return
                    stage = next((name for name in event if name != "__interrupt__"), None)
                    if stage:
                        self._update(run_id, stage=stage)
                        self.db.execute("INSERT OR IGNORE INTO completed_stages (run_id, name) VALUES (?, ?)", (run_id, stage))
                        self.db.commit()
            snapshot = graph.get_state(config)
            with self.lock:
                if self._row(run_id)["status"] == "cancelling":
                    self._update(run_id, status="cancelled")
                elif snapshot.interrupts:
                    pause = snapshot.interrupts[0].value
                    self._update(run_id, status="waiting_for_clarification", round=pause["round"])
                else:
                    state = ProjectState(**snapshot.values)
                    status = "failed" if state.status in (ProjectStatus.FAILED, ProjectStatus.COMPLETED_WITH_FAILURES) else "completed"
                    self._update(run_id, status=status)
        except Exception:
            with self.lock:
                self._update(run_id, status="failed")
            raise

    def detail(self, run_id):
        with self.lock:
            row = self._row(run_id)
            if row is None:
                raise HTTPException(404, "Run not found")
            graph = self._graph(run_id)
            snapshot = graph.get_state({"configurable": {"thread_id": run_id}})
            state = ProjectState(**snapshot.values) if snapshot.values else None
            pause = snapshot.interrupts[0].value if snapshot.interrupts else None
            clarification = None
            if row["status"] == "waiting_for_clarification" and pause:
                clarification = {"round": pause["round"], "questions": [{"id": str(i), "prompt": q} for i, q in enumerate(pause["questions"])]}
            files = []
            if state:
                files = [{"path": path, "written": file.written} for path, file in state.code_manifest.files.items() if file.written]
            completed = {item["name"] for item in self.db.execute("SELECT name FROM completed_stages WHERE run_id=?", (run_id,))}
            stages = [{"name": name, "status": "completed" if name in completed else "running" if state and name == state.current_agent and row["status"] in ACTIVE else "pending"} for name in STAGES]
            agents = [{"name": name, "status": next(stage["status"] for stage in stages if stage["name"] == name)} for name in ("database", "backend", "frontend")]
            verification = {"status": "pending"}
            if "runtime" in completed and state:
                verdict = state.runtime.verdict.value
                verification = {"status": "passed" if verdict in ("passed", "repaired") else "failed" if verdict == "failed" else "skipped"}
            elif state and state.current_agent == "runtime" and row["status"] in ACTIVE:
                verification = {"status": "running"}
            return {"run_id": run_id, "prompt": row["prompt"], "status": row["status"], "created_at": row["created_at"], "updated_at": row["updated_at"], "stages": stages, "agents": agents, "written_files": files, "clarification": clarification, "verification": verification, "preview": None, "output_path": str(self.root / "workspaces" / run_id / "output")}

    def list(self):
        with self.lock:
            rows = self.db.execute("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 50").fetchall()
            return {"runs": [self.detail(row["run_id"]) for row in rows]}

    def answer(self, run_id, submission):
        with self.lock:
            row = self._row(run_id)
            if row is None:
                raise HTTPException(404, "Run not found")
            if row["status"] != "waiting_for_clarification" or submission.round != row["round"]:
                raise HTTPException(409, "Clarification is no longer active")
            snapshot = self._graph(run_id).get_state({"configurable": {"thread_id": run_id}})
            if not snapshot.interrupts:
                raise HTTPException(409, "Clarification is no longer active")
            questions = snapshot.interrupts[0].value["questions"]
            if len(submission.answers) != len(questions) or [a.id for a in submission.answers] != [str(i) for i in range(len(questions))] or any(not a.answer.strip() for a in submission.answers):
                raise HTTPException(422, "Submit one nonempty answer per question")
            updated = self.db.execute(
                "UPDATE runs SET status='queued', updated_at=? WHERE run_id=? AND status='waiting_for_clarification' AND round=?",
                (_now(), run_id, submission.round),
            )
            self.db.commit()
            if updated.rowcount != 1:
                raise HTTPException(409, "Clarification is no longer active")
            threading.Thread(target=self._run, args=(run_id, [a.answer.strip() for a in submission.answers]), daemon=True).start()
            return self.detail(run_id)

    def cancel(self, run_id):
        with self.lock:
            row = self._row(run_id)
            if row is None:
                raise HTTPException(404, "Run not found")
            if row["status"] in ("queued", "waiting_for_clarification"):
                self.db.execute("UPDATE runs SET status='cancelled', updated_at=? WHERE run_id=? AND status IN ('queued','waiting_for_clarification')", (_now(), run_id))
                self.db.commit()
            elif row["status"] == "running":
                self.db.execute("UPDATE runs SET status='cancelling', updated_at=? WHERE run_id=? AND status='running'", (_now(), run_id))
                self.db.commit()
            return self.detail(run_id)


def create_app(root: Path | None = None, graph_factory=build_graph) -> FastAPI:
    app = FastAPI()
    manager = RunManager(root or Path(__file__).resolve().parent.parent / "run_data", graph_factory)
    app.state.run_manager = manager

    @app.get("/api/runs")
    def list_runs():
        return manager.list()

    @app.post("/api/runs")
    def start_run(request: StartRequest):
        return manager.start(request.prompt)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        return manager.detail(run_id)

    @app.post("/api/runs/{run_id}/clarification")
    def answer_run(run_id: str, request: AnswersRequest):
        return manager.answer(run_id, request)

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        return manager.cancel(run_id)

    return app
