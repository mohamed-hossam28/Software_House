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
