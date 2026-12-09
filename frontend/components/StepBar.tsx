"use client";

import { useState } from "react";
import { LABELS } from "./Sidebar";
import type { GradingState } from "@/lib/useGradingStream";

/** Step mode (testing): the run pauses before every LangGraph node until the teacher approves it. */
export function StepBar({ state, onStep }: { state: GradingState; onStep: (runToEnd: boolean) => Promise<void> }) {
  const [sending, setSending] = useState(false);
  if (state.status !== "paused" || !state.paused) {
    return state.stepMode && state.status === "running" ? (
      <section className="stepbar running">Step mode · running <b>{state.activeNode ? LABELS[state.activeNode] : "…"}</b></section>
    ) : null;
  }
  const sub = state.paused.submission_id ? state.submissions[state.paused.submission_id] : null;
  const who = sub ? (sub.student_name ?? sub.raw_name ?? sub.submission_id) : null;
  const go = async (runToEnd: boolean) => { setSending(true); try { await onStep(runToEnd); } finally { setSending(false); } };

  return (
    <section className="stepbar">
      <div>
        Next step: <b>{state.paused.next.map((n) => LABELS[n] ?? n).join(", ")}</b>
        {who && <small> · {who}</small>}
      </div>
      <div className="stepbar-actions">
        <button className="primary" disabled={sending} onClick={() => go(false)}>Approve ▶</button>
        <button className="secondary" disabled={sending} onClick={() => go(true)}>Run to end ⏩</button>
      </div>
    </section>
  );
}
