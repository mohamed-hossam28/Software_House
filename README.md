# Software_House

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
