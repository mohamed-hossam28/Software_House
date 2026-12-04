"use client";

import { useEffect, useState, type FormEvent } from "react";
import { api, runPath, type BuildRun } from "@/lib/api";

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function Home({ navigate = (path) => window.location.assign(path) }: { navigate?: (path: string) => void } = {}) {
  const [prompt, setPrompt] = useState("");
  const [runs, setRuns] = useState<BuildRun[]>([]);
  const [historyState, setHistoryState] = useState<"loading" | "ready" | "error">("loading");
  const [historyError, setHistoryError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");

  async function loadHistory() {
    setHistoryState("loading");
    try {
      setRuns(await api.listRuns());
      setHistoryState("ready");
    } catch (error) {
      setHistoryError(error instanceof Error ? error.message : "Could not load recent builds.");
      setHistoryState("error");
    }
  }

  useEffect(() => {
    void loadHistory();
  }, []);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = prompt.trim();
    if (!text || submitting) return;
    setSubmitting(true);
    setSubmitError("");
    try {
      const { run_id } = await api.startRun(text);
      navigate(runPath(run_id));
    } catch (error) {
      setSubmitError(error instanceof Error ? error.message : "Could not start the build.");
      setSubmitting(false);
    }
  }

  return (
    <main className="page">
      <a className="skip-link" href="#page-title">Skip to content</a>
      <header className="topbar">
        <a className="brand" href="/" aria-label="Software House home">
          <span className="brand-mark" aria-hidden="true">SH</span>
          <span>Software House</span>
        </a>
        <span className="topbar-note">Local build workspace</span>
      </header>

      <section className="hero" aria-labelledby="page-title">
        <div className="eyebrow"><span className="signal" /> YOUR NEXT BUILD STARTS HERE</div>
        <h1 id="page-title">Describe what you want to build.</h1>
        <p className="lede">Give Software House a plain-text prompt. Follow the work and return to any build from its link.</p>
        <form onSubmit={handleSubmit} className="prompt-card">
          <label htmlFor="build-prompt">Describe the app</label>
          <textarea
            id="build-prompt"
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            placeholder="A small app for tracking tasks with due dates and a simple dashboard…"
            rows={5}
            required
            aria-describedby={submitError ? "prompt-help submit-error" : "prompt-help"}
          />
          <div className="form-footer">
            <span id="prompt-help">Start with the problem, users, and key features.</span>
            <button type="submit" disabled={submitting || !prompt.trim()}>
              {submitting ? "Starting…" : "Start build"}
              <span aria-hidden="true">↗</span>
            </button>
          </div>
          {submitError && <p className="error" id="submit-error" role="alert">{submitError}</p>}
        </form>
      </section>

      <section className="history" aria-labelledby="recent-title">
        <div className="section-heading">
          <div>
            <span className="section-kicker">YOUR WORKSPACE</span>
            <h2 id="recent-title">Recent Build runs</h2>
          </div>
          <span className="section-count">{runs.length.toString().padStart(2, "0")}</span>
        </div>
        {historyState === "loading" && <p className="muted" role="status">Loading recent builds…</p>}
        {historyState === "error" && (
          <div className="state-card" role="alert">
            <p>{historyError}</p>
            <button className="secondary-button" type="button" onClick={() => void loadHistory()}>Try again</button>
          </div>
        )}
        {historyState === "ready" && runs.length === 0 && (
          <div className="state-card">
            <strong>No builds yet</strong>
            <p>Start with a prompt above. Your Build runs will appear here.</p>
          </div>
        )}
        {historyState === "ready" && runs.length > 0 && (
          <ul className="run-list">
            {runs.map((run) => (
              <li key={run.run_id}>
                <a href={runPath(run.run_id)} aria-label={`${run.prompt} — ${run.status}`}>
                  <span className="run-icon" aria-hidden="true">↗</span>
                  <span className="run-main"><strong>{run.prompt}</strong><small>{formatDate(run.created_at)}</small></span>
                  <span className={`status status-${run.status}`}>{run.status.replaceAll("_", " ")}</span>
                </a>
              </li>
            ))}
          </ul>
        )}
      </section>
      <footer className="footer">Software House · Build locally, inspect everything.</footer>
    </main>
  );
}
