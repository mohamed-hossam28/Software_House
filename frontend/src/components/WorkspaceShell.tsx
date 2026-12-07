"use client";

import type { ReactNode } from "react";
import { ProjectSidebar } from "./ProjectSidebar";

export function WorkspaceShell({ children, currentRunId, home = false }: { children: ReactNode; currentRunId?: string; home?: boolean }) {
  return <div className="app-shell">
    <a className="skip-link" href="#workspace-content">Skip to content</a>
    <ProjectSidebar initiallyOpen currentRunId={currentRunId} />
    <div className="workspace-main">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Software House home">Software House <span className="brand-caption">Workspace</span></a>
        <span className="workspace-label"><span className="signal" aria-hidden="true" /> Local workspace</span>
      </header>
      <main id="workspace-content" tabIndex={-1} className={`chat-main ${home ? "home-chat" : "build-chat"}`}>{children}</main>
    </div>
  </div>;
}
