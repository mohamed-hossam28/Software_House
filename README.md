# Software_House

## Local web app (Windows)

One-time setup from the repository root:

```powershell
python -m pip install -r backend/requirements.txt
python -m playwright install chromium
cd frontend
npm ci
npm run build
cd ..
```

Start Software House with one command:

```powershell
python -m backend.start
```

The browser opens at `http://127.0.0.1:8000/`. Submit a prompt, review it, then approve or cancel. After approval the Orchestrator dispatches a simulated Requirements specialist. It echoes the approved request as a summary. The Orchestrator checks the return and checkpoints its decision. The demo ends before code generation. Only one build can be active. Reopen the build from the sidebar or refresh its URL to resume while the server runs.

**Stopping the server loses unfinished progress and session history.** The demo keeps checkpoints in memory and leaves delivered files and existing SQLite records untouched. Run a single server process. Rebuild the frontend with `npm run build` in `frontend/` after frontend changes.

Use `POST /api/runs` with `{"prompt":"Build a task tracker"}`, then inspect `GET /api/runs/{run_id}`. Send the returned `revision` and `decision_id` with `"approved": true` to `POST /api/runs/{run_id}/resume`, or use `POST /api/runs/{run_id}/cancel`. Stale and duplicate decisions return HTTP 409. A fresh server returns HTTP 404 for previous IDs.

The run detail includes `stages`, the Orchestrator's `review` and the accepted `result`. Failed reviews expose a reason and no result. To exercise another scripted implementation, pass a `registry` mapping role names to `Specialist` registrations to `create_app`. Each entry declares capabilities, an entry point and Pydantic input and output schemas. The demo grants access to the approved prompt only.

The existing durable pipeline is available by passing `graph_factory=build_graph` to `create_web_app`. The provider settings below apply to that pipeline.

## Codex provider

Install the Codex CLI and sign in with `codex login`. Set `DEFAULT_PROVIDER=codex`
in `.env` to use it across the pipeline, or use a per-agent setting such as
`BACKEND_PROVIDER=codex`. Leave the corresponding model setting empty to use
GPT-6 Luna. Set `CODEX_BIN` in the process environment if Codex
is outside PATH, or set `CODEX_TIMEOUT` to override the 900-second timeout.

Each completion starts a new saved Codex session in a temporary directory with
a read-only sandbox. The provider uses the CLI's existing authentication and
skips its user configuration.

## Antigravity provider

Install the Antigravity CLI (`agy`):

- **macOS / Linux:** `curl -fsSL https://antigravity.google/cli/install.sh | bash`
- **Windows (PowerShell):** `irm https://antigravity.google/cli/install.ps1 | iex`

Run `agy` once interactively and complete sign-in so headless mode (`agy -p`)
can use your cached local credentials.

Set `DEFAULT_PROVIDER=antigravity` in `.env` to use it across the pipeline, or
configure a single agent such as `BACKEND_PROVIDER=antigravity`. Leave
`DEFAULT_MODEL` (or `<AGENT>_MODEL`) empty to use the default model, Gemini 4
Hydrogen (Medium) (`gemini-4-hydrogen-medium`). To override the model globally
or per agent, set `DEFAULT_MODEL` or `<AGENT>_MODEL` to a slug from `agy models`
(for example, `gemini-4-neon-high` or `gemini-4-carbon-high`). Set
`ANTIGRAVITY_BIN` in the environment if `agy` is outside `PATH`, or set
`ANTIGRAVITY_TIMEOUT` to override the 900-second timeout.

Each completion runs `agy -p --output-format json` in an isolated empty
temporary directory with `--sandbox` and `--disable-slash-commands`, without
auto-approving tool permissions or modifying project files.
