"use client";

import { PIPELINE, type NodeName } from "@/lib/types";
import type { GradingState as S } from "@/lib/useGradingStream";

export const LABELS: Record<NodeName, string> = {
  ingest_and_ocr: "OCR (local)",
  split_and_identify: "Split & match names",
  personal_ocr: "Re-read with student's handwriting model",
  verify_ocr: "Check OCR quality",
  classify_assignment: "Classify assignment",
  grade_multiple_choice: "Grade answers",
  spell_check_filter: "Spell check (SymSpell)",
  rubric_or_rag_eval: "Rubric / standards (MiniLM)",
  generate_feedback: "Feedback (Claude)",
  next_submission: "Next paper",
  export_csv: "Export CSV",
};

export function PipelineStatus({ state }: { state: S }) {
  const sub = state.currentId ? state.submissions[state.currentId] : null;
  return (
    <section className="pipeline">
      <h3>Pipeline {sub && <small>— {sub.student_name ?? sub.raw_name ?? sub.submission_id}</small>}</h3>
      <ol>
        {PIPELINE.map((n) => {
          const cls = state.activeNode === n ? "active" : state.completedNodes.includes(n) ? "done" : "";
          return <li key={n} className={cls}>{LABELS[n]}</li>;
        })}
      </ol>
    </section>
  );
}

export function ResultsTable({ state }: { state: S }) {
  if (!state.results.length) return null;
  return (
    <section className="results">
      <h3>
        Grades
        {state.csvUrl && <a href={state.csvUrl} download>Download CSV</a>}
      </h3>
      <table>
        <thead><tr><th>Student</th><th>Assignment</th><th>Score</th></tr></thead>
        <tbody>
          {state.results.map((r, i) => (
            <tr key={i} title={r.feedback}>
              <td>{r.student_name}</td>
              <td>{r.assignment_id}</td>
              <td>{r.score}/{r.max_score} <small>({r.percent}%)</small></td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function FeedbackCard({ state }: { state: S }) {
  const sub = state.currentId ? state.submissions[state.currentId] : null;
  const parts = sub?.feedback_parts;
  if (!parts) return null;
  return (
    <section className="feedback">
      <h3>Feedback</h3>
      <p><b>Understanding.</b> {parts.understanding}</p>
      <p><b>Next steps.</b> {parts.extension}</p>
      <p><b>Praise.</b> {parts.praise}</p>
    </section>
  );
}

export function EventLog({ state }: { state: S }) {
  return (
    <section className="log">
      <h3>Log</h3>
      <ul>
        {state.log.slice(-40).reverse().map((l) => (
          <li key={l.t + l.message} className={l.level}>{l.message}</li>
        ))}
      </ul>
    </section>
  );
}
