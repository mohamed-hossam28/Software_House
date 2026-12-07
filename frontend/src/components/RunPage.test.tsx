import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { RunPage } from "./RunPage";
import { api } from "@/lib/api";
import Page from "@/app/runs/page";
import { cancelledRun, cancellingRun, completedRun, failedRun, interruptedRun, previewFailedRun, previewStartingRun, previewStoppedRun, runningRun, waitingRun } from "@/test/fixtures";

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn());
  vi.spyOn(api, "listRuns").mockResolvedValue([]);
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

it("loads a run from its URL and renders progress and written files", async () => {
  window.history.replaceState({}, "", "/runs/run-123");
  vi.mocked(fetch).mockResolvedValue(
    new Response(JSON.stringify(runningRun), { status: 200 }),
  );
  render(<Page />);
  expect(await screen.findByText("Planning")).toBeInTheDocument();
  expect(screen.getByText("backend/main.py")).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "Coding agents" })).toBeInTheDocument();
  expect(fetch).toHaveBeenCalledWith("/api/runs/run-123", expect.any(Object));
});

it("submits one labelled clarification batch and resumes the run", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(waitingRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(runningRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  const field = await screen.findByRole("textbox", { name: "Who will use this app?" });
  fireEvent.change(field, { target: { value: "My team" } });
  fireEvent.click(screen.getByRole("button", { name: "Submit answers" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/runs/run-123/clarification", expect.objectContaining({ method: "POST", body: JSON.stringify({ round: 1, answers: [{ id: "q1", answer: "My team" }] }) })));
  expect(await screen.findByText("The build is progressing. Questions appear here when needed.")).toBeInTheDocument();
});

it("keeps answers on validation error and refreshes a stale round", async () => {
  const nextRound = { ...waitingRun, clarification: { round: 2, questions: [{ id: "q2", prompt: "Which devices?" }] } };
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(waitingRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Answer is too short" }), { status: 422 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Stale round" }), { status: 409 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(nextRound), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  const field = await screen.findByRole("textbox", { name: "Who will use this app?" });
  fireEvent.change(field, { target: { value: "Team" } });
  fireEvent.click(screen.getByRole("button", { name: "Submit answers" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Answer is too short");
  expect(field).toHaveValue("Team");
  fireEvent.click(screen.getByRole("button", { name: "Submit answers" }));
  expect(await screen.findByRole("button", { name: "Refresh run" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Refresh run" }));
  expect(await screen.findByRole("textbox", { name: "Which devices?" })).toBeInTheDocument();
});

it("requests cancellation and shows backend cancellation states with partial files", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(runningRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(cancellingRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(cancelledRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  fireEvent.click(await screen.findByRole("button", { name: "Cancel build" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/runs/run-123/cancel", expect.objectContaining({ method: "POST" })));
  expect(await screen.findByText(/Cancellation requested/)).toBeInTheDocument();
  expect(screen.getByText("backend/main.py")).toBeInTheDocument();
});

it("polls an active run and renders interrupted state with written files", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(runningRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(interruptedRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  expect(await screen.findByText("Planning")).toBeInTheDocument();
  expect(await screen.findByText(/Build interrupted/ , {}, { timeout: 2500 })).toBeInTheDocument();
  expect(screen.getByText("backend/main.py")).toBeInTheDocument();
  expect(fetch).toHaveBeenCalledTimes(2);
});

it("keeps the clarification area distinct from run results", async () => {
  vi.mocked(fetch).mockResolvedValue(
    new Response(JSON.stringify(waitingRun), { status: 200 }),
  );
  render(<RunPage pathname="/runs/run-123" />);
  expect(await screen.findByText("Who will use this app?")).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: /results/i })).toBeInTheDocument();
});

it("shows passed verification and a ready preview with reopen and stop controls", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(completedRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(completedRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ preview: null }), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(previewStoppedRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-456" />);
  expect(await screen.findByText("passed")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: /Open App preview/ })).toHaveAttribute("href", "http://127.0.0.1:8421");
  fireEvent.click(screen.getByRole("button", { name: "Reopen App preview" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/runs/run-456/preview", expect.objectContaining({ method: "POST" })));
  fireEvent.click(screen.getByRole("button", { name: "Stop App preview" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/preview/stop", expect.objectContaining({ method: "POST" })));
  expect(await screen.findByRole("button", { name: "Start App preview" })).toBeInTheDocument();
});

it("shows preview startup error separately from successful verification and allows retry", async () => {
  vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify(previewFailedRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-456" />);
  expect(await screen.findByText("App did not become ready.")).toBeInTheDocument();
  expect(screen.getByText("passed")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start App preview" })).toBeInTheDocument();
});

it("polls preview startup after the build completes", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(previewStartingRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(completedRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-456" />);
  expect(await screen.findByRole("button", { name: "Starting preview…" })).toBeDisabled();
  expect(await screen.findByRole("link", { name: /Open App preview/ }, { timeout: 2500 })).toBeInTheDocument();
});

it("shows a backend preview failure after a start request", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(previewStoppedRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(previewFailedRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-456" />);
  fireEvent.click(await screen.findByRole("button", { name: "Start App preview" }));
  expect(await screen.findByText("App did not become ready.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start App preview" })).toBeInTheDocument();
});

it("shows failed verification and partial output with preview start available", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(failedRun), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ output_path: failedRun.output_path }), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  expect(await screen.findByText("The generated app did not pass verification.")).toBeInTheDocument();
  expect(screen.getByText("backend/main.py")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start App preview" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Open output folder" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/runs/run-123/output/open", expect.objectContaining({ method: "POST" })));
});

it("shows skipped verification and keeps partial output accessible", async () => {
  vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify(interruptedRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  expect(await screen.findByText("Build stopped after a server restart.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Open output folder" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start App preview" })).toBeInTheDocument();
});

it("highlights the running phase and coding agent", async () => {
  vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify(runningRun), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  expect((await screen.findByText("Planning")).closest("li")).toHaveAttribute("aria-current", "step");
  expect(screen.getByText("Backend").closest("li")).toHaveClass("phase-running");
  expect(screen.getByText("Frontend").closest("li")).not.toHaveClass("phase-running");
});

it.each([failedRun, cancelledRun, interruptedRun])("allows preview startup for $status builds", async (run) => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(JSON.stringify(run), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ ...run, preview: completedRun.preview }), { status: 200 }));
  render(<RunPage pathname="/runs/run-123" />);
  fireEvent.click(await screen.findByRole("button", { name: "Start App preview" }));
  expect(await screen.findByRole("link", { name: /Open App preview/ })).toBeInTheDocument();
  expect(fetch).toHaveBeenCalledWith("/api/runs/run-123/preview", expect.objectContaining({ method: "POST" }));
});
