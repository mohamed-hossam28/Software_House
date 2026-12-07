import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Home } from "./Home";
import { completedRun, runningRun } from "@/test/fixtures";

const push = vi.fn();

beforeEach(() => {
  push.mockReset();
  vi.stubGlobal("fetch", vi.fn());
});
afterEach(() => vi.unstubAllGlobals());

it("submits a plain-text prompt and navigates to the returned active run", async () => {
  vi.mocked(fetch)
    .mockResolvedValueOnce(new Response(JSON.stringify({ runs: [] }), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ run_id: "active-42" }), { status: 200 }));
  render(<Home navigate={push} />);
  fireEvent.change(screen.getByLabelText(/describe the app/i), {
    target: { value: "A local recipe organizer" },
  });
  fireEvent.click(screen.getByRole("button", { name: /start build/i }));
  await waitFor(() => expect(push).toHaveBeenCalledWith("/runs/active-42"));
  expect(fetch).toHaveBeenCalledWith(
    "/api/runs",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ prompt: "A local recipe organizer" }),
    }),
  );
});

it("loads recent runs and links each one to its direct URL", async () => {
  vi.mocked(fetch).mockResolvedValue(
    new Response(JSON.stringify({ runs: [runningRun, completedRun] }), { status: 200 }),
  );
  render(<Home />);
  expect(await screen.findAllByRole("link", { name: /build a simple task tracker/i })).toHaveLength(2);
  expect(screen.getAllByRole("link", { name: /build a simple task tracker/i })[0]).toHaveAttribute(
    "href",
    "/runs/run-123",
  );
  const link = screen.getAllByRole("link", { name: /build a simple task tracker/i })[0];
  const activated = vi.fn();
  link.addEventListener("click", (event) => {
    activated((event.currentTarget as HTMLAnchorElement).pathname);
    event.preventDefault(); // jsdom does not navigate to another page.
  }, { once: true });
  fireEvent.click(link);
  expect(activated).toHaveBeenCalledWith("/runs/run-123");
});

it("toggles past builds without losing the prompt", async () => {
  vi.mocked(fetch).mockImplementation(async () => new Response(JSON.stringify({ runs: [completedRun] }), { status: 200 }));
  render(<Home />);
  await screen.findByRole("link", { name: /build a simple task tracker/i });
  fireEvent.change(screen.getByLabelText(/describe the app/i), { target: { value: "Keep this draft" } });
  fireEvent.click(screen.getByRole("button", { name: "Close sidebar" }));
  expect(screen.queryByRole("complementary", { name: "Past builds" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Open sidebar" }));
  expect(screen.getByRole("complementary", { name: "Past builds" })).toBeInTheDocument();
  expect(screen.getByLabelText(/describe the app/i)).toHaveValue("Keep this draft");
});

it("uses a suggested idea in the composer and returns focus to the toggle on close", async () => {
  vi.mocked(fetch).mockImplementation(async () => new Response(JSON.stringify({ runs: [] }), { status: 200 }));
  render(<Home />);
  fireEvent.click(screen.getByRole("button", { name: /task tracker/i }));
  expect((screen.getByLabelText(/describe the app/i) as HTMLTextAreaElement).value).toContain("task tracker");
  expect(screen.getByLabelText(/describe the app/i)).toHaveFocus();
  fireEvent.keyDown(screen.getByRole("complementary", { name: "Past builds" }), { key: "Escape" });
  await waitFor(() => expect(screen.getByRole("button", { name: "Open sidebar" })).toHaveFocus());
  expect(screen.getByRole("button", { name: "Open sidebar" })).toHaveAttribute("aria-expanded", "false");
});

it("opens a mobile drawer with keyboard focus contained and restores focus on Escape", async () => {
  vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
  vi.mocked(fetch).mockImplementation(async () => new Response(JSON.stringify({ runs: [] }), { status: 200 }));
  render(<Home />);
  expect(screen.queryByRole("dialog", { name: "Past builds" })).not.toBeInTheDocument();
  const toggle = screen.getByRole("button", { name: "Open sidebar" });
  fireEvent.click(toggle);
  const drawer = screen.getByRole("dialog", { name: "Past builds" });
  expect(drawer).toHaveAttribute("aria-modal", "true");
  expect(screen.getByRole("button", { name: "Close sidebar" })).toHaveFocus();
  expect(document.body.style.overflow).toBe("hidden");
  await screen.findByText("No builds yet");
  const last = screen.getByRole("link", { name: "New build" });
  last.focus();
  fireEvent.keyDown(last, { key: "Tab" });
  expect(drawer.querySelector("a")).toHaveFocus();
  fireEvent.keyDown(drawer, { key: "Escape" });
  expect(toggle).toHaveFocus();
  expect(document.body.style.overflow).toBe("");
});
