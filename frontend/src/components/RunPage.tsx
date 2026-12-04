"use client";

import { useEffect, useState } from "react";
import { api, ApiError, runIdFromPath, type BuildRun, type Clarification } from "@/lib/api";

const ACTIVE = new Set(["queued", "running", "waiting_for_clarification", "cancelling"]);

function ClarificationForm({ runId, clarification, onUpdate }: { runId: string; clarification: Clarification; onUpdate: (run: BuildRun) => void }) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [stale, setStale] = useState(false);

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError("");
    try {
      const updated = await api.submitClarification(runId, clarification.round, clarification.questions.map((question) => ({ id: question.id, answer: answers[question.id]?.trim() ?? "" })));
      onUpdate(updated);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 409) {
        setStale(true);
        setError("This clarification round changed. Refresh the run before answering again.");
      } else {
        setError(cause instanceof Error ? cause.message : "Could not submit answers.");
      }
    } finally {
      setPending(false);
    }
  }

  async function refresh() {
    setPending(true);
    try {
      onUpdate(await api.getRun(runId));
      setStale(false);
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not refresh this Build run.");
    } finally {
      setPending(false);
    }
  }

  return <form className="clarification" onSubmit={submit}>
    <span className="pill">Clarification round {clarification.round}</span>
    <p className="muted">The Requirements agent needs more detail to continue.</p>
    {error && <p className="error" role="alert">{error}</p>}
    {clarification.questions.map((question) => <div className="clarification-field" key={question.id}>
      <label htmlFor={`answer-${question.id}`}>{question.prompt}</label>
      <textarea id={`answer-${question.id}`} value={answers[question.id] ?? ""} required disabled={pending || stale} onChange={(event) => setAnswers((current) => ({ ...current, [question.id]: event.target.value }))} />
    </div>)}
    {stale ? <button className="secondary-button" type="button" onClick={refresh} disabled={pending}>Refresh run</button>
      : <button className="action-button" type="submit" disabled={pending}>{pending ? "Submitting answers…" : "Submit answers"}</button>}
  </form>;
}

export function RunPage({ pathname }: { pathname: string }) {
  const runId = runIdFromPath(pathname);
  const [run, setRun] = useState<BuildRun | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [retry, setRetry] = useState(0);
  const [actionError, setActionError] = useState("");
  const [cancelling, setCancelling] = useState(false);
  const [previewPending, setPreviewPending] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [outputPending, setOutputPending] = useState(false);
  const [outputError, setOutputError] = useState("");

  async function startPreview() {
    if (!runId) return;
    setPreviewPending(true);
    setPreviewError("");
    try {
      setRun(await api.startPreview(runId));
    } catch (cause) {
      setPreviewError(cause instanceof Error ? cause.message : "Could not start App preview.");
      try { setRun(await api.getRun(runId)); } catch { /* Keep current run visible. */ }
    } finally {
      setPreviewPending(false);
    }
  }

  async function stopPreview() {
    if (!runId) return;
    setPreviewPending(true);
    setPreviewError("");
    try {
      await api.stopPreview();
      setRun((current) => current ? { ...current, preview: null } : current);
      try { setRun(await api.getRun(runId)); } catch { /* The stop response already cleared the preview. */ }
    } catch (cause) {
      setPreviewError(cause instanceof Error ? cause.message : "Could not stop App preview.");
    } finally {
      setPreviewPending(false);
    }
  }

  async function openOutput() {
    if (!runId) return;
    setOutputPending(true);
    setOutputError("");
    try {
      await api.openOutput(runId);
    } catch (cause) {
      setOutputError(cause instanceof Error ? cause.message : "Could not open output folder.");
    } finally {
      setOutputPending(false);
    }
  }

  async function cancel() {
    if (!runId) return;
    setCancelling(true);
    setActionError("");
    try {
      setRun(await api.cancelRun(runId));
      setRetry((value) => value + 1);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 409) {
        try { setRun(await api.getRun(runId)); }
        catch { setActionError("Run state changed. Try refreshing the page."); }
      } else {
        setActionError(cause instanceof Error ? cause.message : "Could not cancel this Build run.");
      }
    } finally {
      setCancelling(false);
    }
  }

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
        if (ACTIVE.has(latest.status) || latest.preview?.status === "starting") timer = setTimeout(load, 1000);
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
              {run.agents && run.agents.length > 0 && <div className="agent-progress"><h3>Coding agents</h3><ul className="stage-list">{run.agents.map((agent) => <li key={agent.name}><span className="stage-name">{agent.name}</span><span className="stage-status">{agent.status}</span></li>)}</ul></div>}
            </section>
            <section className="panel controls-panel" aria-labelledby="controls-title">
              <div className="panel-heading"><span className="section-kicker">02 / ACTIVE RUN</span><h2 id="controls-title">Build controls</h2></div>
              {run.status === "waiting_for_clarification" && run.clarification ? (
                <ClarificationForm key={run.clarification.round} runId={run.run_id} clarification={run.clarification} onUpdate={setRun} />
              ) : (
                <p className="muted">{run.status === "cancelling" ? "Cancellation requested. Waiting for the build to stop…" : run.status === "cancelled" ? "Build cancelled. Written files remain available below." : run.status === "interrupted" ? "Build interrupted. Written files remain available below." : ACTIVE.has(run.status) ? "The build is progressing. Questions appear here when needed." : "This Build run is no longer active."}</p>
              )}
              {actionError && <p className="error" role="alert">{actionError}</p>}
              {["queued", "running", "waiting_for_clarification"].includes(run.status) && <button className="secondary-button" type="button" onClick={cancel} disabled={cancelling}>{cancelling ? "Cancelling…" : "Cancel build"}</button>}
            </section>
            <section className="panel files-panel" aria-labelledby="files-title">
              <div className="panel-heading"><span className="section-kicker">03 / OUTPUT</span><h2 id="files-title">Written files</h2></div>
              {run.output_path && <><p className="output-path">{run.output_path}</p><button className="secondary-button" type="button" onClick={openOutput} disabled={outputPending}>{outputPending ? "Opening folder…" : "Open output folder"}</button></>}
              {outputError && <p className="error" role="alert">{outputError}</p>}
              {run.written_files.every((file) => !file.written) ? <p className="muted">Files will appear as Coding agents write them.</p> : (
                <ul className="file-list">{run.written_files.filter((file) => file.written).map((file) => <li key={file.path}>{file.path}</li>)}</ul>
              )}
            </section>
            <section className="panel results-panel" aria-labelledby="results-title">
              <div className="panel-heading"><span className="section-kicker">04 / RESULTS</span><h2 id="results-title">Results</h2></div>
              <div className="result-row"><span>Runtime verification</span><strong>{run.verification?.status ?? "Pending"}</strong></div>
              {run.verification?.detail && <p className="muted">{run.verification.detail}</p>}
              <div className="result-row"><span>App preview</span><strong>{run.preview?.status ?? (run.verification?.status === "passed" ? "Not running" : "Unavailable")}</strong></div>
              {run.preview?.error && <p className="error" role="alert">{run.preview.error}</p>}
              {previewError && <p className="error" role="alert">{previewError}</p>}
              {run.verification?.status === "passed" && <div className="preview-actions">
                <button className="secondary-button" type="button" onClick={startPreview} disabled={previewPending || run.preview?.status === "starting"}>{previewPending || run.preview?.status === "starting" ? "Starting preview…" : run.preview?.status === "running" ? "Reopen App preview" : "Start App preview"}</button>
                {run.preview?.status === "running" && <button className="secondary-button" type="button" onClick={stopPreview} disabled={previewPending}>Stop App preview</button>}
              </div>}
              {run.preview?.status === "running" && run.preview.url && <a className="text-link" href={run.preview.url} target="_blank" rel="noopener noreferrer">Open App preview ↗</a>}
            </section>
          </div>
        </>
      )}
      <footer className="footer">Software House · Build locally, inspect everything.</footer>
    </main>
  );
}
