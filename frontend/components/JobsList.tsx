"use client";

import { useCallback, useEffect, useState } from "react";
import type { JobSummary } from "@/lib/types";
import { API_URL } from "@/lib/useGradingStream";

/** Recent grading runs, with open / delete / clear-all (for quickly resetting while testing). */
export function JobsList({ onOpen, refreshKey }: { onOpen: (id: string) => void; refreshKey?: unknown }) {
  const [jobs, setJobs] = useState<JobSummary[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const r = await fetch(`${API_URL}/jobs`);
      if (!r.ok) throw new Error(`${r.status}`);
      setJobs(await r.json());
      setErr(null);
    } catch (e) {
      setErr(`Can't reach the grading server (${e instanceof Error ? e.message : e})`);
    }
  }, []);

  useEffect(() => { load(); }, [load, refreshKey]);
  useEffect(() => {
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [load]);

  async function del(id: string | null) {
    if (id === null && !confirm("Delete every graded stack, its scans and results?")) return;
    await fetch(`${API_URL}/jobs${id ? `/${id}` : ""}`, { method: "DELETE" });
    load();
  }

  return (
    <section className="jobs card">
      <h2>
        Graded stacks
        {!!jobs?.length && <button className="danger small" onClick={() => del(null)}>Clear all</button>}
      </h2>
      {err && <p className="error-text">{err}</p>}
      {jobs && !jobs.length && <p className="hint">Nothing yet.</p>}
      <ul>
        {jobs?.map((j) => (
          <li key={j.job_id}>
            <button className="link" onClick={() => onOpen(j.job_id)}>
              <b>{new Date(j.created * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}</b>
              <span>{j.filename} · {j.pages} page{j.pages === 1 ? "" : "s"}{j.step_mode ? " · step mode" : ""}</span>
            </button>
            <span className={`status status-${j.status}`}>{j.status}</span>
            <button className="icon" onClick={() => del(j.job_id)} aria-label="Delete">🗑</button>
          </li>
        ))}
      </ul>
    </section>
  );
}
