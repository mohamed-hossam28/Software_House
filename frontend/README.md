# Software House frontend

The frontend is a statically exported Next.js app. Run `npm ci`, then `npm run build` in this directory. FastAPI serves `frontend/out/index.html` at `/`, `frontend/out/runs/index.html` at every `/runs/{run_id}`, and the exported assets from `frontend/out/_next/`. This route fallback is required for direct links and page reloads.

The browser API is same-origin. `src/lib/api.ts` owns all requests and types:

| Method | Path | Request | Response |
| --- | --- | --- | --- |
| GET | `/api/runs` | — | `{ "runs": BuildRun[] }` |
| POST | `/api/runs` | `{ "prompt": string }` | `{ "run_id": string }` |
| GET | `/api/runs/{run_id}` | — | `BuildRun` |
| POST | `/api/runs/{run_id}/clarification` | `{ "round": number, "answers": [{ "id": string, "answer": string }] }` | `BuildRun` |
| POST | `/api/runs/{run_id}/cancel` | — | `BuildRun` |
| POST | `/api/runs/{run_id}/preview` | — | `BuildRun` |
| POST | `/api/preview/stop` | — | `{ "preview": null }` |
| POST | `/api/runs/{run_id}/output/open` | — | `{ "output_path": string }` |

`BuildRun` includes `run_id`, `prompt`, `status`, `created_at`, `updated_at`, `stages`, `agents`, `written_files`, `clarification`, `verification`, `preview`, and `output_path`. See the type for field detail. The test-only fixtures in `src/test/fixtures.ts` cover running, waiting, completed, preview failure, and interruption. No fixture data is used in the app.

Run `npm run typecheck` and `npm test` before building.
