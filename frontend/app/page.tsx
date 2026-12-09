"use client";

import Link from "next/link";
import { useState } from "react";
import { HitlPanel } from "@/components/HitlPanel";
import { JobsList } from "@/components/JobsList";
import { OcrView } from "@/components/OcrView";
import { ScanCanvas } from "@/components/ScanCanvas";
import { ScanCapture } from "@/components/ScanCapture";
import { GradingSliders } from "@/components/GradingSliders";
import { EventLog, FeedbackCard, PipelineStatus, ResultsTable } from "@/components/Sidebar";
import { StepBar } from "@/components/StepBar";
import { API_URL, useGradingStream } from "@/lib/useGradingStream";

/** "Settings: harshness 50, creativity 30" / "Re-grading … with harshness 90, creativity 30" from the run log. */
function usedSettings(log: { message: string }[]) {
  for (const l of log) {
    const m = /harshness (\d+), creativity (\d+)/.exec(l.message);
    if (m) return { harshness: Number(m[1]), creativity: Number(m[2]) };
  }
  return null;
}

export default function Home() {
  const { state, upload, open, resume, step } = useGradingStream();
  const [regrading, setRegrading] = useState(false);

  async function regrade() {
    if (!state.jobId) return;
    setRegrading(true);
    const r = await fetch(`${API_URL}/jobs/${state.jobId}/regrade`, { method: "POST" });
    setRegrading(false);
    if (r.ok) open(((await r.json()) as { job_id: string }).job_id);
  }
  const [follow, setFollow] = useState(true);
  const [view, setView] = useState<"markup" | "ocr">("markup");

  // ---------- no job open: scan screen + recent stacks ----------
  if (!state.jobId) {
    return (
      <main className="home">
        <header className="topbar">
          <h1>🪄 FeedbackWizard</h1>
          <Link href="/gradebook" className="navlink">Gradebook</Link>
          <Link href="/handwriting" className="navlink">Handwriting</Link>
          <Link href="/course" className="navlink">Course files</Link>
          <Link href="/profile" className="navlink">Profile</Link>
        </header>
        <div className="home-body">
          {state.status === "error" && <p className="error-text">{state.log.at(-1)?.message}</p>}
          <ScanCapture onGrade={upload} busy={state.status === "uploading"} />
          <section className="card"><GradingSliders /></section>
          <JobsList onOpen={open} />
        </div>
      </main>
    );
  }

  // ---------- a job is open ----------
  const focus = state.interrupt
    ? {
        page: state.interrupt.payload.page,
        bbox: state.interrupt.payload.kind === "identify_student" ? state.interrupt.payload.bbox : null,
      }
    : null;

  return (
    <main className="app">
      <header className="topbar">
        <button className="navlink" onClick={() => open(null)}>← Scan</button>
        <h1>🪄 FeedbackWizard</h1>
        <span className="seg">
          <button className={view === "markup" ? "on" : ""} onClick={() => setView("markup")}>Markup</button>
          <button className={view === "ocr" ? "on" : ""} onClick={() => setView("ocr")}>OCR vs scan</button>
        </span>
        {view === "markup" && (
          <label className="toggle">
            <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow pen
          </label>
        )}
        {(state.status === "done" || state.status === "error") && (
          <button className="secondary small" disabled={regrading} onClick={regrade}
                  title="Grade the same scans again with your current Profile settings">
            {regrading ? "…" : "↻ Re-grade"}
          </button>
        )}
        <Link href="/gradebook" className="navlink">Gradebook</Link>
        <span className={`status status-${state.status}`}>{state.status}</span>
      </header>

      {view === "markup" ? (
        <ScanCanvas pages={state.pages} annotations={state.annotations} focus={focus} follow={follow} />
      ) : (
        <OcrView jobId={state.jobId} refreshKey={`${state.nodeEvents}-${state.status}`} />
      )}

      <aside className="sidebar">
        <StepBar state={state} onStep={step} />
        {state.interrupt && <HitlPanel key={state.interrupt.id} payload={state.interrupt.payload} onSubmit={resume} />}
        <PipelineStatus state={state} />
        <FeedbackCard state={state} />
        <ResultsTable state={state} />
        {(state.status === "done" || state.status === "error") && (
          <GradingSliders onRegrade={regrade} regrading={regrading} used={usedSettings(state.log)} />
        )}
        <EventLog state={state} />
      </aside>
    </main>
  );
}
