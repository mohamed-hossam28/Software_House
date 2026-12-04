"use client";

import { useEffect, useState } from "react";
import { api, runIdFromPath, type BuildRun } from "@/lib/api";

const ACTIVE = new Set(["queued", "running", "waiting_for_clarification", "cancelling"]);

export function RunPage({ pathname }: { pathname: string }) {
  const runId = runIdFromPath(pathname);
  const [run, setRun] = useState<BuildRun | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    if (!runId) {
      setLoading(false);
      setError("This Build run link is invalid.");
      return;
    }
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function load() {
      try {
        const latest = await api.getRun(runId!);
        if (disposed) return;
        setRun(latest);
        setError("");
        setLoading(false);
        if (ACTIVE.has(latest.status)) timer = setTimeout(load, 1000);
      } catch (cause) {
        if (disposed) return;
        setError(cause instanceof Error ? cause.message : "Could not load this Build run.");
        setLoading(false);
      }
    }
    void load();
    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
    };
  }, [runId, retry]);

  return (
    <main className="page" id="run-content" tabIndex={-1}>
      <a className="skip-link" href="#run-content">Skip to content</a>
      <header className="topbar">
        <a className="brand" href="/" aria-label="Software House home">
          <span className="brand-mark" aria-hidden="true">SH</span><span>Software House</span>
        </a>
        <a className="back-link" href="/">← All builds</a>
      </header>
      {loading && <div className="state-card run-loading" role="status">Loading Build run…</div>}
      {error && (
        <div className="state-card run-loading" role="alert">
          <h1>Build run unavailable</h1><p>{error}</p>
          {runId && <button className="secondary-button" type="button" onClick={() => { setLoading(true); setError(""); setRetry((value) => value + 1); }}>Try again</button>}
          <a className="text-link" href="/">Return home</a>
        </div>
      )}
      {run && !error && (
        <>
          <section className="run-hero">
            <div className="eyebrow"><span className="signal" /> BUILD RUN <span className="run-id">{run.run_id}</span></div>
            <div className="run-title-row">
              <h1>{run.prompt}</h1>
              <span className={`status status-${run.status}`}>{run.status.replaceAll("_", " ")}</span>
            </div>
            <p className="sr-only" role="status">Build run status: {run.status.replaceAll("_", " ")}</p>
            <p className="muted">This page updates while the build is active. Save its URL to return later.</p>
          </section>
          <div className="run-grid">
            <section className="panel progress-panel" aria-labelledby="progress-title">
              <div className="panel-heading"><span className="section-kicker">01 / PROGRESS</span><h2 id="progress-title">Pipeline</h2></div>
              {run.stages.length === 0 ? <p className="muted">Waiting for the first stage…</p> : (
                <ol className="stage-list">
                  {run.stages.map((stage, index) => (
                    <li key={stage.name}>
                      <span className={`stage-marker stage-${stage.status}`}>{String(index + 1).padStart(2, "0")}</span>
                      <span className="stage-name">{stage.name}</span>
                      <span className="stage-status">{stage.status}</span>
                    </li>
                  ))}
                </ol>
              )}
            </section>
            <section className="panel controls-panel" aria-labelledby="controls-title">
              <div className="panel-heading"><span className="section-kicker">02 / ACTIVE RUN</span><h2 id="controls-title">Build controls</h2></div>
              {run.clarification ? (
                <div className="clarification">
                  <span className="pill">Clarification round {run.clarification.round}</span>
                  <p className="muted">The Requirements agent needs more detail to continue.</p>
                  <ul>{run.clarification.questions.map((question) => <li key={question.id}>{question.prompt}</li>)}</ul>
                </div>
              ) : (
                <p className="muted">{ACTIVE.has(run.status) ? "The build is progressing. Controls and questions appear here when needed." : "This Build run is no longer active."}</p>
              )}
            </section>
            <section className="panel files-panel" aria-labelledby="files-title">
              <div className="panel-heading"><span className="section-kicker">03 / OUTPUT</span><h2 id="files-title">Written files</h2></div>
              {run.output_path && <p className="output-path">{run.output_path}</p>}
              {run.written_files.every((file) => !file.written) ? <p className="muted">Files will appear as Coding agents write them.</p> : (
                <ul className="file-list">{run.written_files.filter((file) => file.written).map((file) => <li key={file.path}>{file.path}</li>)}</ul>
              )}
            </section>
            <section className="panel results-panel" aria-labelledby="results-title">
              <div className="panel-heading"><span className="section-kicker">04 / RESULTS</span><h2 id="results-title">Results</h2></div>
              <div className="result-row"><span>Runtime verification</span><strong>{run.verification?.status ?? "Pending"}</strong></div>
              {run.verification?.detail && <p className="muted">{run.verification.detail}</p>}
              <div className="result-row"><span>App preview</span><strong>{run.preview?.status ?? "Unavailable"}</strong></div>
              {run.preview?.detail && <p className="muted">{run.preview.detail}</p>}
              {run.preview?.status === "ready" && run.preview.url && <a className="text-link" href={run.preview.url} target="_blank" rel="noopener noreferrer">Open App preview ↗</a>}
            </section>
          </div>
        </>
      )}
      <footer className="footer">Software House · Build locally, inspect everything.</footer>
    </main>
  );
}
