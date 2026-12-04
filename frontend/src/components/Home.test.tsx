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
