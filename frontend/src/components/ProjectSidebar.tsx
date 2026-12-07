"use client";

import { useEffect, useRef, useState } from "react";
import { api, runPath, type BuildRun } from "@/lib/api";
import { Icon } from "./Icon";

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function ProjectSidebar({ initiallyOpen = false, currentRunId }: { initiallyOpen?: boolean; currentRunId?: string }) {
  const [open, setOpen] = useState(initiallyOpen);
  const toggle = useRef<HTMLButtonElement>(null);
  const sidebar = useRef<HTMLElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const [mobile, setMobile] = useState(false);
  const restoreFocus = useRef(false);

  useEffect(() => {
    if (!open && restoreFocus.current) { toggle.current?.focus(); restoreFocus.current = false; }
  }, [open]);

  useEffect(() => {
    if (!window.matchMedia) return;
    const query = window.matchMedia("(max-width: 760px)");
    setMobile(query.matches);
    if (query.matches) setOpen(false);
    const update = () => { setMobile(query.matches); setOpen(!query.matches); };
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!open || !mobile) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeButton.current?.focus();
    return () => { document.body.style.overflow = previousOverflow; };
  }, [open, mobile]);
  const [runs, setRuns] = useState<BuildRun[]>([]);
  const [historyState, setHistoryState] = useState<"loading" | "ready" | "error">("loading");
  const [historyError, setHistoryError] = useState("");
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
    if (open) void loadHistory();
  }, [open]);


  function close() {
    restoreFocus.current = true;
    setOpen(false);
  }

  return <>
    <button ref={toggle} type="button" className="sidebar-toggle icon-button" aria-label="Open sidebar" title="Open sidebar" aria-expanded={open} aria-controls="project-history" onClick={() => setOpen(true)}>
      <Icon name="sidebar" />
    </button>
    <div className="sidebar-backdrop" hidden={!open || !mobile} onClick={close} aria-hidden="true" />
    <aside ref={sidebar} id="project-history" className="project-sidebar" aria-label="Past builds" role={mobile ? "dialog" : "complementary"} aria-modal={mobile && open ? true : undefined} hidden={!open} onKeyDown={(event) => {
      if (event.key === "Escape") { event.preventDefault(); close(); }
      if (event.key === "Tab" && mobile) {
        const items = sidebar.current?.querySelectorAll<HTMLElement>('a[href], button:not(:disabled)');
        if (!items?.length) return;
        const first = items[0], last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      }
    }}>
      <div className="sidebar-heading">
        <a className="sidebar-brand" href="/" aria-label="Software House home"><span className="brand-mark"><Icon name="code" /></span><span>Software House</span></a>
        <button ref={closeButton} type="button" className="sidebar-close icon-button" aria-label="Close sidebar" title="Close sidebar" aria-controls="project-history" onClick={close}><Icon name="close" /></button>
      </div>
      <a className="new-build" href="/"><Icon name="plus" /> New build</a>
      <section className="history" aria-labelledby="recent-title">
        <div className="section-heading">
          <div>
            
            <h2 id="recent-title">Your builds</h2>
          </div>
          <span className="section-count">{runs.length.toString().padStart(2, "0")}</span>
        </div>
        {historyState === "loading" && <p className="muted" role="status">Loading recent builds...</p>}
        {historyState === "error" && (
          <div className="state-card" role="alert">
            <p>{historyError}</p>
            <button className="secondary-button" type="button" onClick={() => void loadHistory()}>Try again</button>
          </div>
        )}
        {historyState === "ready" && runs.length === 0 && (
          <div className="state-card">
            <strong>No builds yet</strong>
            <p>Start a build. Your Build runs will appear here.</p>
          </div>
        )}
        {historyState === "ready" && runs.length > 0 && (
          <ul className="run-list">
            {runs.map((run) => (
              <li key={run.run_id}>
                <a href={runPath(run.run_id)} aria-current={currentRunId === run.run_id ? "page" : undefined} title={run.prompt} aria-label={`${run.prompt} - ${run.status}`}>
                  <span className="run-main"><strong>{run.prompt}</strong><small>{formatDate(run.created_at)}</small></span>
                  <span className={`status status-${run.status}`}>{run.status.replaceAll("_", " ")}</span>
                </a>
              </li>
            ))}
          </ul>
        )}
      </section>

      <div className="sidebar-footer"><span className="profile-mark" aria-hidden="true">SH</span><div><strong>Personal workspace</strong><small>Build something of your own</small></div></div>
    </aside>
  </>;
}
