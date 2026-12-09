"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { API_URL } from "@/lib/useGradingStream";

interface Student { id: string; name: string; period: string; job?: string }
interface Assignment {
  id: string; title: string; kind: "auto" | "essay" | "mcq"; points: number | null;
  rubric: string | null; answer_key: Record<string, string> | null; prompt: string | null;
  source: string; type: "mcq" | "essay" | null; questions: number; rubric_criteria: string[]; has_prompt: boolean;
}
interface Grade { score: number; source: "import" | "teacher" | "auto"; raw?: string; job?: string }
interface Book {
  students: Student[]; assignments: Assignment[]; grades: Record<string, Record<string, Grade>>;
  imports: Record<string, number>; rubric_files: string[];
}

async function api(path: string, method = "GET", body?: unknown) {
  const r = await fetch(`${API_URL}${path}`, {
    method, headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).detail ?? msg; } catch { /* plain text */ }
    throw new Error(msg);
  }
  return r.json();
}

const SOURCE_LABEL = { import: "from your uploaded gradebook", teacher: "typed by you", auto: "graded by FeedbackWizard" };

export default function GradebookPage() {
  const [book, setBook] = useState<Book | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [period, setPeriod] = useState("All");
  const [editing, setEditing] = useState<Assignment | "new" | null>(null);
  const [addingStudent, setAddingStudent] = useState(false);

  const load = useCallback(async () => {
    try { setBook(await api("/gradebook")); } catch (e) { setMsg(`Can't load the gradebook: ${(e as Error).message}`); }
  }, []);
  useEffect(() => { load(); }, [load]);

  const periods = useMemo(() => Array.from(new Set(book?.students.map((s) => s.period) ?? [])).sort(), [book]);
  const rows = useMemo(
    () => (book?.students ?? []).filter((s) => period === "All" || s.period === period)
      .sort((a, b) => a.period.localeCompare(b.period) || a.name.localeCompare(b.name)),
    [book, period],
  );

  async function saveCell(s: Student, a: Assignment, value: string) {
    const old = book?.grades[s.id]?.[a.id]?.score;
    const score = value.trim() === "" ? null : Number(value);
    if (score !== null && Number.isNaN(score)) return;
    if ((score ?? undefined) === old) return;
    try {
      await api("/gradebook/grades", "PUT", { student_id: s.id, assignment_id: a.id, score });
      load();
    } catch (e) { setMsg((e as Error).message); }
  }

  async function removeStudent(s: Student) {
    if (!confirm(`Remove ${s.name} and all their scores from the gradebook?`)) return;
    await api(`/gradebook/students/${encodeURIComponent(s.id)}`, "DELETE");
    load();
  }

  return (
    <main className="home">
      <header className="topbar">
        <Link href="/" className="navlink">← Scan</Link>
        <h1>Gradebook</h1>
        <Link href="/handwriting" className="navlink">Handwriting</Link>
        <Link href="/course" className="navlink">Course files</Link>
        <Link href="/profile" className="navlink">Profile</Link>
      </header>
      <div className="home-body wide">
        {msg && <p className="hint" role="status">{msg}</p>}
        <section className="card">
          <h2>
            Scores
            <small>
              {book ? `${book.students.length} students · ${book.assignments.length} assignments` : "loading…"}
            </small>
          </h2>
          <div className="gb-toolbar">
            <div className="seg">
              {["All", ...periods].map((p) => (
                <button key={p} className={p === period ? "on" : ""} onClick={() => setPeriod(p)}>{p || "No period"}</button>
              ))}
            </div>
            <div className="gb-actions">
              <button className="secondary" onClick={() => setEditing("new")}>+ Assignment</button>
              <button className="secondary" onClick={() => setAddingStudent(true)}>+ Student</button>
              <a className="secondary" href={`${API_URL}/gradebook.csv`} download>Download CSV</a>
            </div>
          </div>

          {book && book.students.length === 0 && book.assignments.length === 0 && (
            <p className="hint">
              Empty for now. Upload your gradebook CSV / spreadsheet on <Link href="/course">Course files</Link> to
              start from it, or add students and assignments here.
            </p>
          )}

          {book && (book.students.length > 0 || book.assignments.length > 0) && (
            <div className="gb-scroll">
              <table className="gb">
                <thead>
                  <tr>
                    <th className="gb-name">Student</th>
                    {book.assignments.map((a) => (
                      <th key={a.id}>
                        <button className="gb-col" onClick={() => setEditing(a)} title="Edit assignment">
                          <span>{a.title}</span>
                          <small>{a.type === "mcq" ? `MC · ${a.questions} q` : a.rubric_criteria.length ? "rubric" : "essay"}
                            {a.points ? ` · /${a.points}` : ""}</small>
                        </button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((s) => (
                    <tr key={s.id}>
                      <th className="gb-name">
                        <span>{s.name}</span>
                        <small>{s.period}</small>
                        <button className="gb-x" onClick={() => removeStudent(s)} aria-label={`Remove ${s.name}`}>×</button>
                      </th>
                      {book.assignments.map((a) => {
                        const g = book.grades[s.id]?.[a.id];
                        return (
                          <td key={a.id} className={g ? `src-${g.source}` : ""}
                              title={g ? `${SOURCE_LABEL[g.source]}${g.raw ? ` (raw ${g.raw})` : ""}` : ""}>
                            <input key={`${g?.score ?? ""}`} defaultValue={g?.score ?? ""} inputMode="decimal"
                                   aria-label={`${s.name}, ${a.title}`}
                                   onBlur={(e) => saveCell(s, a, e.target.value)}
                                   onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="hint gb-legend">
            <span className="src-auto">graded here</span> <span className="src-teacher">typed by you</span>{" "}
            <span className="src-import">imported</span> — grading never overwrites a score you typed. Clear a cell to remove it.
          </p>
        </section>

        {editing && book && (
          <AssignmentForm a={editing === "new" ? null : editing} rubrics={book.rubric_files}
                          onDone={() => { setEditing(null); load(); }} />
        )}
        {addingStudent && book && (
          <StudentForm periods={periods} onDone={() => { setAddingStudent(false); load(); }} />
        )}

        {book && Object.keys(book.imports).length > 0 && (
          <p className="hint">
            Imported from {Object.keys(book.imports).join(", ")}. Re-uploading a spreadsheet merges it in again: new
            students and columns are added, and nothing here is deleted.
          </p>
        )}
      </div>
    </main>
  );
}

function AssignmentForm({ a, rubrics, onDone }: { a: Assignment | null; rubrics: string[]; onDone: () => void }) {
  const [title, setTitle] = useState(a?.title ?? "");
  const [kind, setKind] = useState<Assignment["kind"]>(a?.kind ?? "essay");
  const [points, setPoints] = useState(a?.points?.toString() ?? "");
  const [rubric, setRubric] = useState(a?.rubric ?? "");
  const [key, setKey] = useState(a?.answer_key ? Object.entries(a.answer_key).map(([q, v]) => `${q} ${v}`).join(", ") : "");
  const [prompt, setPrompt] = useState(a?.prompt ?? "");
  const [err, setErr] = useState<string | null>(null);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    const body = { title, kind, points: points ? Number(points) : null, rubric: rubric || null,
                   answer_key: kind === "essay" ? null : key, prompt };
    try {
      if (a) await api(`/gradebook/assignments/${encodeURIComponent(a.id)}`, "PUT", body);
      else await api("/gradebook/assignments", "POST", body);
      onDone();
    } catch (x) { setErr((x as Error).message); }
  }
  async function remove() {
    if (!a || !confirm(`Delete "${a.title}" and every score in its column?`)) return;
    await api(`/gradebook/assignments/${encodeURIComponent(a.id)}`, "DELETE");
    onDone();
  }

  return (
    <section className="card">
      <h2>{a ? `Edit “${a.title}”` : "New assignment"}</h2>
      <form className="gb-form" onSubmit={save}>
        <label>Title<input value={title} onChange={(e) => setTitle(e.target.value)} required autoFocus /></label>
        <div className="seg">
          {(["essay", "mcq", "auto"] as const).map((k) => (
            <button type="button" key={k} className={kind === k ? "on" : ""} onClick={() => setKind(k)}>
              {{ essay: "Essay / written", mcq: "Multiple choice", auto: "Decide from course files" }[k]}
            </button>
          ))}
        </div>
        <label>Points <small>(optional; scores are scaled to this)</small>
          <input type="number" min="0" step="any" inputMode="decimal" value={points} onChange={(e) => setPoints(e.target.value)} />
        </label>
        {kind !== "mcq" && (
          <label>Rubric
            <select value={rubric} onChange={(e) => setRubric(e.target.value)}>
              <option value="">{kind === "auto" ? "Match a rubric file by name" : "None: grade against the closest state standard"}</option>
              {rubrics.map((r) => <option key={r} value={r}>{r}</option>)}
            </select>
          </label>
        )}
        {kind !== "essay" && (
          <label>Answer key <small>(1 A, 2 C, 3 B… {kind === "auto" ? "or leave blank to use a matching answer-key file" : ""})</small>
            <textarea rows={3} value={key} onChange={(e) => setKey(e.target.value)} />
          </label>
        )}
        <label>Prompt / question text <small>(optional; helps recognize scans of this assignment)</small>
          <textarea rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </label>
        {err && <p className="hitl-err">{err}</p>}
        <div className="row">
          {a && <button type="button" className="danger" onClick={remove}>Delete</button>}
          <button type="button" className="secondary" onClick={onDone}>Cancel</button>
          <button type="submit" className="primary">{a ? "Save" : "Add"}</button>
        </div>
      </form>
    </section>
  );
}

function StudentForm({ periods, onDone }: { periods: string[]; onDone: () => void }) {
  const [name, setName] = useState("");
  const [period, setPeriod] = useState(periods[0] ?? "");
  const [id, setId] = useState("");
  const [err, setErr] = useState<string | null>(null);
  return (
    <section className="card">
      <h2>New student</h2>
      <form className="gb-form" onSubmit={async (e) => {
        e.preventDefault();
        try { await api("/gradebook/students", "POST", { name, period, id: id || null }); onDone(); }
        catch (x) { setErr((x as Error).message); }
      }}>
        <label>Name<input value={name} onChange={(e) => setName(e.target.value)} required autoFocus /></label>
        <label>Period<input value={period} onChange={(e) => setPeriod(e.target.value)} list="gb-periods" />
          <datalist id="gb-periods">{periods.map((p) => <option key={p} value={p} />)}</datalist>
        </label>
        <label>Student ID <small>(optional)</small><input value={id} onChange={(e) => setId(e.target.value)} /></label>
        {err && <p className="hitl-err">{err}</p>}
        <div className="row">
          <button type="button" className="secondary" onClick={onDone}>Cancel</button>
          <button type="submit" className="primary">Add</button>
        </div>
      </form>
    </section>
  );
}
