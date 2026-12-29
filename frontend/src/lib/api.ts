export type RunStatus =
  | "waiting_for_user"
  | "queued"
  | "running"
  | "waiting_for_clarification"
  | "cancelling"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

export type StageStatus = "pending" | "running" | "completed" | "failed" | "skipped";

export interface BuildStage {
  name: string;
  status: StageStatus;
}

export interface CodingAgent {
  name: string;
  status: StageStatus;
}

export interface WrittenFile {
  path: string;
  written: boolean;
}

export interface Clarification {
  round: number;
  questions: Array<{ id: string; prompt: string }>;
}

export interface Verification {
  status: "pending" | "running" | "passed" | "failed" | "skipped";
  detail?: string;
}

export interface Preview {
  status: "starting" | "running" | "failed";
  run_id: string;
  url: string | null;
  error: string | null;
}

export interface BuildRun {
  revision?: number;
  decision_id?: string | null;
  review?: { invocation_id: string; accepted: boolean; reason?: string } | null;
  result?: { artifacts: Array<{ kind: "requirements_summary"; summary: string }> } | null;
  run_id: string;
  prompt: string;
  status: RunStatus;
  created_at: string;
  updated_at: string;
  stages: BuildStage[];
  agents: CodingAgent[];
  written_files: WrittenFile[];
  clarification: Clarification | null;
  verification: Verification | null;
  preview: Preview | null;
  output_path: string | null;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { Accept: "application/json", ...init?.headers },
  });
  if (!response.ok) {
    let message = `Request failed (${response.status}). Please try again.`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      // The fallback message also handles non-JSON server errors.
    }
    throw new ApiError(response.status, message);
  }
  return (await response.json()) as T;
}

export const api = {
  listRuns: async (): Promise<BuildRun[]> => {
    const body = await request<{ runs: BuildRun[] }>("/api/runs");
    return body.runs;
  },
  startRun: (prompt: string): Promise<{ run_id: string }> =>
    request("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    }),
  getRun: (runId: string): Promise<BuildRun> =>
    request(`/api/runs/${encodeURIComponent(runId)}`),
  submitClarification: (runId: string, round: number, answers: Array<{ id: string; answer: string }>): Promise<BuildRun> =>
    request(`/api/runs/${encodeURIComponent(runId)}/clarification`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ round, answers }),
    }),
  approve: (runId: string, revision: number, decisionId: string): Promise<BuildRun> =>
    request(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision, decision_id: decisionId, approved: true }),
    }),
  cancelRun: (runId: string): Promise<BuildRun> =>
    request(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" }),
  startPreview: (runId: string): Promise<BuildRun> =>
    request(`/api/runs/${encodeURIComponent(runId)}/preview`, { method: "POST" }),
  stopPreview: (): Promise<{ preview: null }> =>
    request("/api/preview/stop", { method: "POST" }),
  openOutput: (runId: string): Promise<{ output_path: string }> =>
    request(`/api/runs/${encodeURIComponent(runId)}/output/open`, { method: "POST" }),
};

export function runPath(runId: string): string {
  return `/runs/${encodeURIComponent(runId)}`;
}

export function runIdFromPath(pathname: string): string | null {
  const match = /^\/runs\/([^/]+)\/?$/.exec(pathname);
  if (!match) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return null;
  }
}
