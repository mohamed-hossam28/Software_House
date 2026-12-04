"use client";

import { useEffect, useState } from "react";
import { RunPage } from "@/components/RunPage";

export default function Page() {
  const [pathname, setPathname] = useState<string | null>(null);
  useEffect(() => setPathname(window.location.pathname), []);
  return pathname === null
    ? <main className="page"><div className="state-card run-loading" role="status">Loading Build run…</div></main>
    : <RunPage pathname={pathname} />;
}
