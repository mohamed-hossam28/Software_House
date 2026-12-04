import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { RunPage } from "./RunPage";
import Page from "@/app/runs/page";
import { runningRun, waitingRun } from "@/test/fixtures";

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
  expect(fetch).toHaveBeenCalledWith("/api/runs/run-123", expect.any(Object));
});

it("keeps the clarification area distinct from run results", async () => {
  vi.mocked(fetch).mockResolvedValue(
    new Response(JSON.stringify(waitingRun), { status: 200 }),
  );
  render(<RunPage pathname="/runs/run-123" />);
  expect(await screen.findByText("Who will use this app?")).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: /results/i })).toBeInTheDocument();
});
