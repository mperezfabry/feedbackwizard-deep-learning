"use client";

import { useState } from "react";
import type { ClassifyAssignmentInterrupt, IdentifyStudentInterrupt, InterruptPayload } from "@/lib/types";

type Send = (v: Record<string, unknown>) => Promise<void>;

/** Shown when the graph pauses on a low-confidence decision. Submits via POST /jobs/{id}/resume. */
export function HitlPanel({ payload, onSubmit }: { payload: InterruptPayload; onSubmit: Send }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const send: Send = async (v) => {
    setBusy(true);
    setErr(null);
    try { await onSubmit(v); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  };
  return payload.kind === "identify_student"
    ? <WhoWroteThis p={payload} send={send} busy={busy} err={err} />
    : <WhichAssignment p={payload} send={send} busy={busy} err={err} />;
}

interface Props<T> { p: T; send: Send; busy: boolean; err: string | null }

function WhoWroteThis({ p, send, busy, err }: Props<IdentifyStudentInterrupt>) {
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState(p.raw_name || "");
  const periods = p.periods ?? [];
  const [period, setPeriod] = useState(periods[0] ?? "");

  return (
    <section className="hitl">
      <header>
        <strong>Who wrote this?</strong>
        <span className="conf">match {p.confidence.toFixed(0)}% &lt; threshold</span>
      </header>
      <p>OCR read the name as <code>{p.raw_name || "(blank)"}</code> on page {p.page + 1}.</p>
      {!adding && (
        <>
          <div className="choices">
            {p.candidates.map((c) => (
              <button key={c.student_id} disabled={busy} onClick={() => send({ student_id: c.student_id })}>
                {c.name} <small>{c.score}%</small>
              </button>
            ))}
            <button className="add-new" disabled={busy} onClick={() => setAdding(true)}>
              Not on my roster — add a new student
            </button>
          </div>
          <select disabled={busy} defaultValue="" onChange={(e) => e.target.value && send({ student_id: e.target.value })}>
            <option value="" disabled>Pick from full roster…</option>
            {p.roster.map((s) => (
              <option key={s.student_id} value={s.student_id}>{s.name}{s.period ? ` · ${s.period}` : ""}</option>
            ))}
          </select>
        </>
      )}
      {adding && (
        <form className="hitl-form" onSubmit={(e) => {
          e.preventDefault();
          if (name.trim()) send({ new_student: { name: name.trim(), period: period.trim() } });
        }}>
          <label>Name<input value={name} onChange={(e) => setName(e.target.value)} autoFocus disabled={busy} /></label>
          <label>Period
            <input value={period} onChange={(e) => setPeriod(e.target.value)} list="hitl-periods" disabled={busy}
                   placeholder="e.g. Period 2" />
            <datalist id="hitl-periods">{periods.map((x) => <option key={x} value={x} />)}</datalist>
          </label>
          <div className="row">
            <button type="button" disabled={busy} onClick={() => setAdding(false)}>Back</button>
            <button type="submit" className="go" disabled={busy || !name.trim()}>Add to gradebook &amp; continue</button>
          </div>
        </form>
      )}
      {err && <p className="hitl-err">{err}</p>}
    </section>
  );
}

function WhichAssignment({ p, send, busy, err }: Props<ClassifyAssignmentInterrupt>) {
  const [adding, setAdding] = useState(p.assignments.length === 0);
  const [title, setTitle] = useState("");
  const [kind, setKind] = useState<"essay" | "mcq">("essay");
  const [points, setPoints] = useState("");
  const [rubric, setRubric] = useState("");
  const [key, setKey] = useState("");
  const rubrics = p.rubric_files ?? [];

  return (
    <section className="hitl">
      <header>
        <strong>Which assignment is this?</strong>
        <span className="conf">confidence {(p.confidence * 100).toFixed(0)}%</span>
      </header>
      <p>{p.student_name ?? "Unknown student"} — starting page {p.page + 1}.</p>
      {!adding && (
        <>
          <div className="choices">
            {p.candidates.map((c) => (
              <button key={c.assignment_id} disabled={busy} onClick={() => send({ assignment_id: c.assignment_id })}>
                {c.title} <small>{(c.probability * 100).toFixed(0)}%</small>
              </button>
            ))}
            <button className="add-new" disabled={busy} onClick={() => setAdding(true)}>
              None of these — add a new assignment
            </button>
          </div>
          <select disabled={busy} defaultValue="" onChange={(e) => e.target.value && send({ assignment_id: e.target.value })}>
            <option value="" disabled>All assignments…</option>
            {p.assignments.map((a) => <option key={a.assignment_id} value={a.assignment_id}>{a.title}</option>)}
          </select>
        </>
      )}
      {adding && (
        <form className="hitl-form" onSubmit={(e) => {
          e.preventDefault();
          if (!title.trim()) return;
          send({ new_assignment: {
            title: title.trim(), kind, points: points ? Number(points) : null,
            rubric: kind === "essay" ? rubric || null : null, answer_key: kind === "mcq" ? key : null,
          } });
        }}>
          <label>Title<input value={title} onChange={(e) => setTitle(e.target.value)} autoFocus disabled={busy}
                             placeholder="e.g. Korean War Essay" /></label>
          <div className="seg">
            <button type="button" className={kind === "essay" ? "on" : ""} onClick={() => setKind("essay")}>Essay / written</button>
            <button type="button" className={kind === "mcq" ? "on" : ""} onClick={() => setKind("mcq")}>Multiple choice</button>
          </div>
          <label>Points <small>(optional; the gradebook shows the score out of this)</small>
            <input type="number" min="0" step="any" inputMode="decimal" value={points}
                   onChange={(e) => setPoints(e.target.value)} disabled={busy} />
          </label>
          {kind === "essay" ? (
            <label>Rubric
              <select value={rubric} onChange={(e) => setRubric(e.target.value)} disabled={busy}>
                <option value="">None: grade against the closest state standard</option>
                {rubrics.map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
            </label>
          ) : (
            <label>Answer key <small>(e.g. 1 A, 2 C, 3 B, or just ACB…)</small>
              <textarea rows={3} value={key} onChange={(e) => setKey(e.target.value)} disabled={busy} />
            </label>
          )}
          <div className="row">
            {p.assignments.length > 0 && <button type="button" disabled={busy} onClick={() => setAdding(false)}>Back</button>}
            <button type="submit" className="go" disabled={busy || !title.trim() || (kind === "mcq" && !key.trim())}>
              Add to gradebook &amp; grade
            </button>
          </div>
          <p className="hint">Other papers in this stack that look like this one will be sorted into it automatically.</p>
        </form>
      )}
      {err && <p className="hitl-err">{err}</p>}
    </section>
  );
}
