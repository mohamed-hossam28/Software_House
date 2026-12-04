import type { BuildRun } from "@/lib/api";

export const runningRun: BuildRun = {
  run_id: "run-123",
  prompt: "Build a simple task tracker",
  status: "running",
  created_at: "2026-12-04T10:00:00Z",
  updated_at: "2026-12-04T10:02:00Z",
  stages: [
    { name: "Requirements", status: "completed" },
    { name: "Architecture", status: "completed" },
    { name: "Planning", status: "running" },
    { name: "Coding", status: "pending" },
    { name: "Runtime verification", status: "pending" },
  ],
  agents: [
    { name: "Database", status: "completed" },
    { name: "Backend", status: "running" },
    { name: "Frontend", status: "pending" },
  ],
  written_files: [{ path: "backend/main.py", written: true }],
  clarification: null,
  verification: { status: "pending" },
  preview: null,
  output_path: "C:\\runs\\run-123",
};

export const waitingRun: BuildRun = {
  ...runningRun,
  status: "waiting_for_clarification",
  clarification: {
    round: 1,
    questions: [{ id: "q1", prompt: "Who will use this app?" }],
  },
};

export const completedRun: BuildRun = {
  ...runningRun,
  run_id: "run-456",
  status: "completed",
  stages: runningRun.stages.map((stage) => ({ ...stage, status: "completed" })),
  verification: { status: "passed" },
  preview: { status: "running", run_id: "run-456", url: "http://127.0.0.1:8421", error: null },
};

export const previewFailedRun: BuildRun = {
  ...completedRun,
  preview: { status: "failed", run_id: "run-456", url: null, error: "App did not become ready." },
};

export const interruptedRun: BuildRun = {
  ...runningRun,
  status: "interrupted",
  verification: { status: "skipped", detail: "Build stopped after a server restart." },
};

export const queuedRun: BuildRun = { ...runningRun, status: "queued", stages: [] };
export const cancellingRun: BuildRun = { ...runningRun, status: "cancelling" };
export const cancelledRun: BuildRun = { ...runningRun, status: "cancelled" };
export const failedRun: BuildRun = {
  ...runningRun,
  status: "failed",
  verification: { status: "failed", detail: "The generated app did not pass verification." },
};
export const previewStartingRun: BuildRun = {
  ...completedRun,
  preview: { status: "starting", run_id: "run-456", url: null, error: null },
};
export const previewStoppedRun: BuildRun = {
  ...completedRun,
  preview: null,
};
