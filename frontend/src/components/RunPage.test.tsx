import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { RunPage } from "./RunPage";
import Page from "@/app/runs/page";
import { cancelledRun, cancellingRun, interruptedRun, runningRun, waitingRun } from "@/test/fixtures";

beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
afterEach(() => vi.unstubAllGlobals());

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
