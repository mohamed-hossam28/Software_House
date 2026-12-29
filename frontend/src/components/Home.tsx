"use client";

import { useRef, useState, type FormEvent } from "react";
import { api, runPath } from "@/lib/api";
import { Icon } from "./Icon";
import { WorkspaceShell } from "./WorkspaceShell";

const suggestions = [
  { title: "Task tracker", detail: "Organize a busy team", prompt: "Build a task tracker for my team with due dates, priorities, and a simple dashboard." },
  { title: "Personal portfolio", detail: "Give your work a home", prompt: "Build a personal portfolio with projects, an about page, and a contact form." },
  { title: "Analytics dashboard", detail: "Make sense of the numbers", prompt: "Build an analytics dashboard with key metrics, charts, and date filters." },
];

export function Home({ navigate = (path) => window.location.assign(path) }: { navigate?: (path: string) => void } = {}) {
  const [prompt, setPrompt] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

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

  return <WorkspaceShell home>
    <section className="welcome" aria-labelledby="page-title">
      <span className="welcome-icon"><Icon name="code" width="30" height="30" /></span>
      <p className="welcome-kicker">Local approval demo</p>
      <h1 id="page-title">What would you like to build?</h1>
      <p className="lede">Approve your request to see a simulated Requirements specialist summarize it. This demo stops before code generation.</p>
      <div className="suggestion-list" aria-label="Ideas to get started">
        {suggestions.map((suggestion) => <button key={suggestion.title} className="suggestion" type="button" onClick={() => { setPrompt(suggestion.prompt); input.current?.focus(); }}>
          <span>{suggestion.title}</span><small>{suggestion.detail}</small>
        </button>)}
      </div>
    </section>
    <div className="home-composer">
      <form onSubmit={handleSubmit} className="prompt-card">
        <label className="sr-only" htmlFor="build-prompt">Describe the app</label>
        <textarea ref={input} id="build-prompt" value={prompt} disabled={submitting} onChange={(event) => setPrompt(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }}
          placeholder="Describe the app you want to build..." rows={3} required aria-describedby={submitError ? "prompt-help submit-error" : "prompt-help"} />
        <div className="composer-toolbar">
          <span className="composer-caption"><Icon name="sparkles" width="16" height="16" /> Review request</span>
          <button className="send-button" type="submit" aria-label={submitting ? "Starting build" : "Start build"} disabled={submitting || !prompt.trim()}>
            {submitting ? <span className="activity-spinner" aria-hidden="true" /> : <Icon name="send" />}
          </button>
        </div>
        {submitError && <p className="error" id="submit-error" role="alert">{submitError}</p>}
      </form>
      <p className="composer-help" id="prompt-help">Enter to build <span aria-hidden="true">/</span> Shift + Enter for a new line</p>
      <p className="workspace-footnote">Stopping the server loses unfinished progress.</p>
    </div>
  </WorkspaceShell>;
}
