"use client";

import { useCallback, useEffect, useReducer } from "react";
import type {
  Annotation, GradeRow, GraderEvent, InterruptPayload, NodeName, PageInfo, Submission,
} from "./types";

// Local FastAPI by default; NEXT_PUBLIC_API_URL overrides it (the Dockerfile sets "/api" for a reverse proxy).
export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface GradingState {
  jobId: string | null;
  status: "idle" | "uploading" | "running" | "waiting" | "paused" | "done" | "error";
  stepMode: boolean;
  pages: PageInfo[];
  annotations: Annotation[];              // in arrival order (drives the draw-in animation)
  submissions: Record<string, Submission>;
  currentId: string | null;
  activeNode: NodeName | null;
  completedNodes: NodeName[];             // for the current submission
  interrupt: { id: string; payload: InterruptPayload } | null;
  paused: { next: NodeName[]; submission_id: string | null } | null;
  results: GradeRow[];
  log: { t: number; level: string; message: string }[];
  csvUrl: string | null;
  nodeEvents: number;                     // bumps on every node end (OCR view refreshes on it)
}

const initial: GradingState = {
  jobId: null, status: "idle", stepMode: false, pages: [], annotations: [], submissions: {}, currentId: null,
  activeNode: null, completedNodes: [], interrupt: null, paused: null, results: [], log: [], csvUrl: null,
  nodeEvents: 0,
};

type Action =
  | GraderEvent
  | { type: "_reset"; jobId: string | null; status: GradingState["status"] }
  | { type: "_resumed" }
  | { type: "_stepped"; runToEnd: boolean };

function reducer(s: GradingState, e: Action): GradingState {
  switch (e.type) {
    case "_reset":
      return { ...initial, jobId: e.jobId, status: e.status };
    case "_resumed":
      return { ...s, status: "running", interrupt: null };
    case "_stepped":
      return { ...s, status: "running", paused: null, stepMode: e.runToEnd ? false : s.stepMode };
    case "job":
      return { ...s, jobId: e.job_id, status: "running", stepMode: !!e.step_mode };
    case "page":
      // a page can be re-sent after it's rotated upright → replace it
      return {
        ...s,
        pages: [...s.pages.filter((p) => p.page_index !== e.page.page_index), e.page].sort(
          (a, b) => a.page_index - b.page_index,
        ),
      };
    case "node":
      if (e.status === "start") {
        const newSub = !!e.submission_id && e.submission_id !== s.currentId;
        return {
          ...s,
          status: "running",
          paused: null,
          interrupt: null,            // a node started → any earlier question was answered (matters on replay)
          activeNode: e.node,
          currentId: newSub ? e.submission_id : s.currentId,
          completedNodes: newSub ? [] : s.completedNodes,
        };
      }
      return {
        ...s,
        nodeEvents: s.nodeEvents + 1,
        activeNode: s.activeNode === e.node ? null : s.activeNode,
        completedNodes: s.completedNodes.includes(e.node) ? s.completedNodes : [...s.completedNodes, e.node],
      };
    case "annotation": {
      // Same id = replay after an interrupt/resume — replace in place, don't duplicate.
      const i = s.annotations.findIndex((a) => a.id === e.annotation.id);
      if (i === -1) return { ...s, annotations: [...s.annotations, e.annotation] };
      const next = s.annotations.slice();
      next[i] = e.annotation;
      return { ...s, annotations: next };
    }
    case "submission": {
      const id = e.submission.submission_id;
      return { ...s, submissions: { ...s.submissions, [id]: { ...s.submissions[id], ...e.submission } } };
    }
    case "current":
      return { ...s, currentId: e.submission_id, completedNodes: [] };
    case "interrupt":
      return { ...s, status: "waiting", interrupt: { id: e.interrupt_id, payload: e.payload } };
    case "paused":
      return { ...s, status: "paused", paused: { next: e.next, submission_id: e.submission_id } };
    case "result":
      return { ...s, results: [...s.results, e.row] };
    case "log": {
      const stepOff = e.message.startsWith("Step mode off");
      return {
        ...s,
        stepMode: stepOff ? false : s.stepMode,
        log: [...s.log, { t: Date.now() + s.log.length, level: e.level ?? "info", message: e.message }],
      };
    }
    case "done":
      return { ...s, status: "done", activeNode: null, paused: null, interrupt: null, csvUrl: e.csv_url };
    case "error":
      return { ...s, status: "error", log: [...s.log, { t: Date.now(), level: "error", message: e.message }] };
    default:
      return s;
  }
}

function setJobInUrl(jobId: string | null) {
  const url = new URL(window.location.href);
  if (jobId) url.searchParams.set("job", jobId);
  else url.searchParams.delete("job");
  window.history.replaceState(null, "", url);
}

/** Upload scans, subscribe to the job's SSE stream, and expose HITL resume + step-mode approval. */
export function useGradingStream() {
  const [state, dispatch] = useReducer(reducer, initial);

  // `/?job=<id>` attaches to an existing run (second screen, page reload, opened from the job list).
  // The server replays every event from the start, so the markup animates in again.
  useEffect(() => {
    const job = new URLSearchParams(window.location.search).get("job");
    if (job) dispatch({ type: "_reset", jobId: job, status: "running" });
  }, []);

  useEffect(() => {
    if (!state.jobId) return;
    // EventSource reconnects automatically and sends Last-Event-ID, so the server replays what we missed.
    const es = new EventSource(`${API_URL}/jobs/${state.jobId}/events`);
    es.onmessage = (msg) => {
      const ev = JSON.parse(msg.data) as GraderEvent;
      dispatch(ev);
      if (ev.type === "done" || ev.type === "error") es.close();
    };
    es.onerror = () => {
      // 404 = the job was cleared or the server restarted; stop retrying.
      fetch(`${API_URL}/jobs/${state.jobId}`).then((r) => {
        if (r.status === 404) {
          es.close();
          dispatch({ type: "error", message: "This job no longer exists on the server (cleared or server restarted)." });
        }
      }).catch(() => {});
    };
    return () => es.close();
  }, [state.jobId]);

  /** files: one PDF, or page photos in order. */
  const upload = useCallback(async (files: Blob[] | File[], stepMode: boolean) => {
    dispatch({ type: "_reset", jobId: null, status: "uploading" });
    const body = new FormData();
    files.forEach((f, i) => body.append("files", f, f instanceof File ? f.name : `page-${String(i + 1).padStart(3, "0")}.jpg`));
    body.append("step_mode", stepMode ? "1" : "0");
    const res = await fetch(`${API_URL}/jobs`, { method: "POST", body });
    if (!res.ok) {
      dispatch({ type: "error", message: `Upload failed: ${res.status} ${await res.text()}` });
      return;
    }
    const { job_id } = (await res.json()) as { job_id: string };
    setJobInUrl(job_id);
    dispatch({ type: "_reset", jobId: job_id, status: "running" });
  }, []);

  const open = useCallback((jobId: string | null) => {
    setJobInUrl(jobId);
    dispatch({ type: "_reset", jobId, status: jobId ? "running" : "idle" });
  }, []);

  const resume = useCallback(
    async (value: Record<string, unknown>) => {
      if (!state.jobId) return;
      const res = await fetch(`${API_URL}/jobs/${state.jobId}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value }),
      });
      if (!res.ok) {
        // 400 = the teacher's form needs fixing (e.g. MCQ without a key) → shown in the HITL panel
        let msg = await res.text();
        try { msg = JSON.parse(msg).detail ?? msg; } catch { /* plain text */ }
        throw new Error(msg);
      }
      // Clear the panel; the next interrupt (if any) arrives over SSE.
      dispatch({ type: "_resumed" });
    },
    [state.jobId],
  );

  const step = useCallback(
    async (runToEnd = false) => {
      if (!state.jobId) return;
      const res = await fetch(`${API_URL}/jobs/${state.jobId}/step`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_to_end: runToEnd }),
      });
      if (!res.ok) {
        dispatch({ type: "error", message: `Step failed: ${res.status} ${await res.text()}` });
        return;
      }
      dispatch({ type: "_stepped", runToEnd });
    },
    [state.jobId],
  );

  return { state, upload, open, resume, step };
}
