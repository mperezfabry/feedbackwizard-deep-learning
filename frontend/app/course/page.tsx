"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "@/lib/useGradingStream";

interface CourseInfo {
  gradebook: string | null;
  files: { path: string; kind: string; size: number; modified: number }[];
  students: { id: string; name: string; period: string }[];
  assignments: {
    id: string; title: string; type: "mcq" | "essay";
    answer_key: Record<string, string> | null;
    rubric: { criteria: { name: string; weight_pct: number }[] } | null;
  }[];
  standards: { count: number; source: string[] };
}

const KIND_LABEL: Record<string, string> = {
  gradebook: "Gradebook", rubric: "Rubric", answer_key: "Answer key", standards: "Standards table",
  "standards pdf": "Standards PDF", prompt: "Prompt", unrecognized: "Not recognized", unknown: "Not recognized",
  error: "Couldn't read",
};

export default function CoursePage() {
  const [info, setInfo] = useState<CourseInfo | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const pick = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      const r = await fetch(`${API_URL}/course`);
      if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
      setInfo(await r.json());
    } catch (e) {
      setMsg(`Can't load course: ${e instanceof Error ? e.message : e}`);
    }
  }, []);
  useEffect(() => { load(); }, [load]);

  async function upload(list: FileList | null) {
    if (!list?.length) return;
    setBusy(true);
    const body = new FormData();
    Array.from(list).forEach((f) => body.append("files", f, f.name));
    const r = await fetch(`${API_URL}/course/files`, { method: "POST", body });
    setMsg(r.ok ? `Uploaded ${list.length} file(s). Standards PDFs take ~1 minute to index the first time.` : `Upload failed: ${await r.text()}`);
    setBusy(false);
    load();
  }

  async function remove(path: string) {
    if (!confirm(`Delete ${path}?`)) return;
    await fetch(`${API_URL}/course/files/${path.split("/").map(encodeURIComponent).join("/")}`, { method: "DELETE" });
    load();
  }

  const periods = info ? Array.from(new Set(info.students.map((s) => s.period))) : [];

  return (
    <main className="home">
      <header className="topbar">
        <Link href="/" className="navlink">← Scan</Link>
        <h1>Course files</h1>
        <Link href="/gradebook" className="navlink">Gradebook</Link>
        <Link href="/profile" className="navlink">Profile</Link>
      </header>
      <div className="home-body">
        <section className="card">
          <h2>Upload</h2>
          <p className="hint">
            Gradebook (.csv / .xlsx / .ods: one tab per period or a <code>Period</code> column, a <code>Student</code> column,
            one column per assignment; it's imported into the <Link href="/gradebook">Gradebook</Link>),
            rubrics (<code>Criteria | Percentage of Total | 1 | 2 | 3 | 4</code>), answer keys (<code>Question | Answer</code>),
            and your state standards PDF. Name each rubric / answer key like its gradebook column.
          </p>
          <button className="primary big" disabled={busy} onClick={() => pick.current?.click()}>
            {busy ? "Uploading…" : "Choose files"}
          </button>
          <input ref={pick} type="file" multiple hidden accept=".xlsx,.ods,.csv,.txt,.pdf"
                 onChange={(e) => { upload(e.target.files); e.target.value = ""; }} />
          {msg && <p className="hint">{msg}</p>}
        </section>

        {info && (
          <>
            <section className="card">
              <h2>Files</h2>
              <ul className="files">
                {info.files.map((f) => (
                  <li key={f.path}>
                    <span className="fname">{f.path}</span>
                    <span className={`kind kind-${f.kind.replace(/\s/g, "-")}`}>{KIND_LABEL[f.kind] ?? f.kind}</span>
                    <button className="icon" onClick={() => remove(f.path)} aria-label="Delete">🗑</button>
                  </li>
                ))}
                {!info.files.length && <li className="hint">No files yet.</li>}
              </ul>
            </section>

            <section className="card">
              <h2>Assignments <small>{info.gradebook ? `from ${info.gradebook}` : "(example data — upload a gradebook)"}</small></h2>
              <ul className="assignments">
                {info.assignments.map((a) => (
                  <li key={a.id}>
                    <b>{a.title}</b>
                    {a.type === "mcq" && a.answer_key && <span className="kind kind-answer_key">Multiple choice · {Object.keys(a.answer_key).length} questions</span>}
                    {a.type === "essay" && a.rubric && (
                      <span className="kind kind-rubric">Rubric · {a.rubric.criteria.map((c) => `${c.name} ${c.weight_pct}%`).join(", ")}</span>
                    )}
                    {a.type === "essay" && !a.rubric && <span className="kind kind-standards">No rubric → graded against closest state standard</span>}
                  </li>
                ))}
              </ul>
              <p className="hint">State standards: {info.standards.count} from {info.standards.source.join(", ") || "—"}</p>
            </section>

            <section className="card">
              <h2>Roster <small>{info.students.length} students</small></h2>
              <div className="roster">
                {periods.map((p) => (
                  <div key={p}>
                    <h3>{p}</h3>
                    <ul>{info.students.filter((s) => s.period === p).map((s) => <li key={s.id}>{s.name}</li>)}</ul>
                  </div>
                ))}
              </div>
            </section>
          </>
        )}
      </div>
    </main>
  );
}
