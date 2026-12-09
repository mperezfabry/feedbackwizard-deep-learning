"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { shrink } from "@/components/ScanCapture";
import { API_URL } from "@/lib/useGradingStream";

interface Metrics {
  before: { cer: number | null; loss: number | null; confidence: number | null };
  after: { cer: number | null; loss: number | null; confidence: number | null };
  best_epoch: number; epochs_run: number; seconds: number; device: string;
  lines_used: number; lines_skipped: number; train_examples: number; val_lines: number;
  history: { epoch: number; loss: number; val_loss: number | null; val_cer: number | null; val_confidence: number | null }[];
  examples_before: { truth: string; read: string }[];
  examples_after: { truth: string; read: string }[];
  hyperparameters: Record<string, unknown>;
}
interface ModelInfo { version: string; trained: number; metrics: Metrics }
interface Training { state: "queued" | "training" | "done" | "error"; log: { t: number; message: string }[]; error?: string; metrics?: Metrics }
interface Student { id: string; name: string; period: string; model: ModelInfo | null; training: Training | null; sample_pages: number }

const pct = (v: number | null | undefined, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);

export default function HandwritingPage() {
  const [students, setStudents] = useState<Student[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const r = await fetch(`${API_URL}/handwriting`);
      if (!r.ok) throw new Error(await r.text());
      setStudents((await r.json()).students);
    } catch (e) { setMsg(`Can't load: ${(e as Error).message}`); }
  }, []);
  useEffect(() => {
    load();
    const q = new URLSearchParams(window.location.search).get("student");
    if (q) setSel(q);
  }, [load]);

  const pick = (id: string | null) => {
    setSel(id);
    const u = new URL(window.location.href);
    if (id) u.searchParams.set("student", id); else u.searchParams.delete("student");
    window.history.replaceState(null, "", u.toString());
  };
  const current = students?.find((s) => s.id === sel) ?? null;

  return (
    <main className="home">
      <header className="topbar">
        <Link href="/" className="navlink">← Scan</Link>
        <h1>Handwriting models</h1>
        <Link href="/gradebook" className="navlink">Gradebook</Link>
        <Link href="/profile" className="navlink">Profile</Link>
      </header>
      <div className="home-body">
        {msg && <p className="error-text">{msg}</p>}
        <section className="card">
          <h2>How it works</h2>
          <p className="hint">
            Each student hand-writes the same short script once (e.g. on the first day). Because the text is known, every
            line is a training example: FeedbackWizard fine-tunes a small add-on to the handwriting reader for that student
            (a LoRA adapter, ~30 MB, about a minute on the GPU). From then on, after a paper is matched to the student, its
            handwritten lines are read a second time with their own model.
          </p>
          <a className="secondary" href="/handwriting/script" target="_blank" rel="noreferrer">Print the script ↗</a>
        </section>

        {current ? (
          <StudentPanel key={current.id} s={current} onBack={() => pick(null)} onChange={load} />
        ) : (
          <section className="card">
            <h2>Students <small>{students ? `${students.filter((s) => s.model).length} of ${students.length} have a model` : "loading…"}</small></h2>
            <table className="hw-table">
              <thead><tr><th>Student</th><th>Period</th><th>Handwriting model</th></tr></thead>
              <tbody>
                {students?.map((s) => (
                  <tr key={s.id} onClick={() => pick(s.id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && pick(s.id)}>
                    <td><b>{s.name}</b></td>
                    <td>{s.period}</td>
                    <td><ModelBadge s={s} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </div>
    </main>
  );
}

function ModelBadge({ s }: { s: Student }) {
  if (s.training && (s.training.state === "queued" || s.training.state === "training"))
    return <span className="kind kind-gradebook">{s.training.state}…</span>;
  if (s.model) {
    const m = s.model.metrics;
    return <span className="kind kind-rubric">✓ trained · error {pct(m.before.cer)} → {pct(m.after.cer)}</span>;
  }
  if (s.sample_pages) return <span className="kind kind-unknown">sample uploaded, not trained</span>;
  return <span className="hint">—</span>;
}

function StudentPanel({ s, onBack, onChange }: { s: Student; onBack: () => void; onChange: () => void }) {
  const [st, setSt] = useState<Student>(s);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const pickRef = useRef<HTMLInputElement>(null);
  const logEnd = useRef<HTMLDivElement>(null);
  const [ver, setVer] = useState(0);                 // bust the sample image cache after a new upload

  const refresh = useCallback(async () => {
    const r = await fetch(`${API_URL}/handwriting/${encodeURIComponent(s.id)}`);
    if (r.ok) setSt({ ...s, ...(await r.json()) });
  }, [s]);
  const running = st.training?.state === "queued" || st.training?.state === "training";
  useEffect(() => {
    if (!running) return;
    const t = setInterval(refresh, 2000);
    return () => clearInterval(t);
  }, [running, refresh]);
  useEffect(() => { if (st.training?.state === "done") onChange(); }, [st.training?.state, onChange]);
  useEffect(() => { logEnd.current?.scrollIntoView({ block: "nearest" }); }, [st.training?.log.length]);

  async function upload(list: FileList | null) {
    if (!list?.length) return;
    setBusy(true); setErr(null);
    try {
      const body = new FormData();
      for (const f of Array.from(list)) {
        const isPdf = f.name.toLowerCase().endsWith(".pdf");
        body.append("files", isPdf ? f : await shrink(f), isPdf ? f.name : f.name.replace(/\.\w+$/, "") + ".jpg");
      }
      const r = await fetch(`${API_URL}/handwriting/${encodeURIComponent(s.id)}/sample`, { method: "POST", body });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? r.statusText);
      setVer((v) => v + 1);
      await refresh();
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  }
  async function train() {
    setBusy(true); setErr(null);
    const r = await fetch(`${API_URL}/handwriting/${encodeURIComponent(s.id)}/train`, { method: "POST" });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).detail ?? r.statusText);
    await refresh();
    setBusy(false);
  }
  async function forget() {
    if (!confirm(`Delete ${s.name}'s handwriting model? Their papers go back to the generic reader.`)) return;
    await fetch(`${API_URL}/handwriting/${encodeURIComponent(s.id)}/model`, { method: "DELETE" });
    await refresh(); onChange();
  }

  const m = st.training?.metrics ?? st.model?.metrics ?? null;
  return (
    <>
      <section className="card">
        <h2>
          <span><button className="navlink" onClick={onBack}>← Students</button> {st.name} <small>{st.period}</small></span>
          <ModelBadge s={st} />
        </h2>
        <p className="hint">
          1) {st.name} writes the <a href="/handwriting/script" target="_blank" rel="noreferrer">script</a> on ruled paper,
          one script line per ruled line. 2) Photograph or scan it. 3) Train.
        </p>
        <div className="hw-actions">
          <button className="secondary" disabled={busy || running} onClick={() => pickRef.current?.click()}>
            {st.sample_pages ? "Replace sample" : "Upload sample"}
          </button>
          <input ref={pickRef} type="file" hidden multiple accept="image/*,.pdf"
                 onChange={(e) => { upload(e.target.files); e.target.value = ""; }} />
          <button className="primary" disabled={busy || running || !st.sample_pages} onClick={train}>
            {running ? "Training…" : st.model ? "Retrain" : "Train"}
          </button>
          {st.model && !running && <button className="danger" onClick={forget}>Delete model</button>}
        </div>
        {err && <p className="error-text">{err}</p>}
        {st.sample_pages > 0 && (
          <div className="hw-thumbs">
            {Array.from({ length: st.sample_pages }, (_, i) => (
              <a key={i} href={`${API_URL}/handwriting/${encodeURIComponent(s.id)}/sample/${i}.png?v=${ver}`} target="_blank" rel="noreferrer">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={`${API_URL}/handwriting/${encodeURIComponent(s.id)}/sample/${i}.png?v=${ver}`} alt={`Sample page ${i + 1}`} />
              </a>
            ))}
          </div>
        )}
      </section>

      {st.training && (
        <section className="card">
          <h2>Training <small>{st.training.state}</small></h2>
          <div className="hw-log">
            {st.training.log.map((l, i) => <div key={i}>{l.message}</div>)}
            {st.training.error && <div className="error-text">{st.training.error}</div>}
            <div ref={logEnd} />
          </div>
        </section>
      )}

      {m && <Results m={m} trained={st.model?.trained} />}
    </>
  );
}

function Results({ m, trained }: { m: Metrics; trained?: number }) {
  return (
    <section className="card">
      <h2>Result <small>{trained ? new Date(trained * 1000).toLocaleString() : ""}</small></h2>
      <div className="hw-stats">
        <div><span>Character error (held-out lines)</span><b>{pct(m.before.cer)} → {pct(m.after.cer)}</b></div>
        <div><span>Reader confidence (held-out lines)</span><b>{pct(m.before.confidence, 0)} → {pct(m.after.confidence, 0)}</b></div>
        <div><span>Data</span><b>{m.lines_used} lines → {m.train_examples} examples, {m.val_lines} held out</b></div>
        <div><span>Training</span><b>{m.epochs_run} epochs (best {m.best_epoch}) · {m.seconds} s on {m.device === "cuda" ? "GPU" : "CPU"}</b></div>
      </div>
      {m.history.length > 1 && (
        <div className="hw-charts">
          <MiniLine title="Held-out loss" data={m.history.map((h) => [h.epoch, h.val_loss])} base={m.before.loss} best={m.best_epoch} fmt={(v) => v.toFixed(3)} />
          <MiniLine title="Held-out character error" data={m.history.map((h) => [h.epoch, h.val_cer])} base={m.before.cer} best={m.best_epoch} fmt={(v) => pct(v)} />
        </div>
      )}
      {m.examples_after.length > 0 && (
        <table className="hw-examples">
          <thead><tr><th>Written</th><th>Generic reader</th><th>Personal model</th></tr></thead>
          <tbody>
            {m.examples_after.map((e, i) => {
              const b = m.examples_before.find((x) => x.truth === e.truth);
              return (
                <tr key={i}>
                  <td>{e.truth}</td>
                  <td className={b && b.read !== e.truth ? "warn-text" : ""}>{b?.read ?? "—"}</td>
                  <td className={e.read !== e.truth ? "warn-text" : ""}>{e.read}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      <details className="derived">
        <summary>Every epoch, and the hyperparameters</summary>
        <table className="hw-examples">
          <thead><tr><th>Epoch</th><th>Train loss</th><th>Held-out loss</th><th>Held-out error</th><th>Confidence</th></tr></thead>
          <tbody>
            {m.history.map((h) => (
              <tr key={h.epoch} className={h.epoch === m.best_epoch ? "best" : ""}>
                <td>{h.epoch}{h.epoch === m.best_epoch ? " (kept)" : ""}</td><td>{h.loss}</td><td>{h.val_loss ?? "—"}</td>
                <td>{pct(h.val_cer)}</td><td>{pct(h.val_confidence, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <pre className="hw-hp">{JSON.stringify(m.hyperparameters, null, 1)}</pre>
      </details>
    </section>
  );
}

/** One series per chart (never two y-axes): epochs on x, the generic model's value as a dashed
 *  baseline, the kept (best) epoch marked; hover a point for its value. */
function MiniLine({ title, data, base, best, fmt }: {
  title: string; data: [number, number | null][]; base: number | null; best: number; fmt: (v: number) => string;
}) {
  const pts = data.filter((d): d is [number, number] => d[1] != null);
  const [hover, setHover] = useState<number | null>(null);
  if (!pts.length) return null;
  const W = 300, H = 140, L = 44, R = 10, T = 12, B = 26;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]).concat(base ?? []);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y1 = Math.max(...ys) * 1.1 || 1;
  const X = (x: number) => L + ((x - x0) / Math.max(1, x1 - x0)) * (W - L - R);
  const Y = (y: number) => T + (1 - y / y1) * (H - T - B);
  const h = hover != null ? pts.find((p) => p[0] === hover) : null;
  return (
    <figure className="mini">
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} by epoch`}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={L} x2={W - R} y1={Y(y1 * f)} y2={Y(y1 * f)} className="grid" />
            <text x={L - 6} y={Y(y1 * f) + 4} className="tick" textAnchor="end">{fmt(y1 * f)}</text>
          </g>
        ))}
        {xs.map((x) => (x === x0 || x === x1 || x === best) && (
          <text key={x} x={X(x)} y={H - 8} className="tick" textAnchor="middle">{x}</text>
        ))}
        {base != null && (
          <g>
            <line x1={L} x2={W - R} y1={Y(base)} y2={Y(base)} className="baseline" />
            <text x={W - R} y={Y(base) - 4} className="tick" textAnchor="end">generic {fmt(base)}</text>
          </g>
        )}
        <line x1={X(best)} x2={X(best)} y1={T} y2={H - B} className="bestline" />
        <polyline points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} className="series" />
        {pts.map((p) => (
          <g key={p[0]} onMouseEnter={() => setHover(p[0])} onMouseLeave={() => setHover(null)}>
            <circle cx={X(p[0])} cy={Y(p[1])} r={12} className="hit" />
            <circle cx={X(p[0])} cy={Y(p[1])} r={p[0] === best ? 5 : 3.5} className={p[0] === best ? "dot best" : "dot"} />
          </g>
        ))}
        {h && (
          <g pointerEvents="none">
            <rect x={Math.min(X(h[0]) + 8, W - 108)} y={Math.max(T, Y(h[1]) - 30)} width={100} height={22} rx={4} className="tip" />
            <text x={Math.min(X(h[0]) + 14, W - 102)} y={Math.max(T, Y(h[1]) - 30) + 15} className="tiptext">
              epoch {h[0]}: {fmt(h[1])}
            </text>
          </g>
        )}
      </svg>
    </figure>
  );
}
