"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "@/lib/useGradingStream";

interface Profile {
  grading: { harshness: number; creativity: number };
  thresholds: { sim_lo: number; sim_hi: number; thesis_ok: number; conv_rates: number[]; level_bias: number };
  tone: string;
  api_key: { set: boolean; hint: string | null; updated: number | null };
  processing: { when_gpu_offline: "wait" | "cpu" };
  worker: { enabled: boolean; online: boolean; name: string; device: string; last_seen: number | null;
            queued: number; in_progress: number };
}

const harshLabel = (h: number) => (h < 25 ? "Gentle" : h < 45 ? "Lenient" : h <= 55 ? "Balanced" : h < 85 ? "Strict" : "Very strict");
const creativeLabel = (c: number) => (c < 25 ? "Plain & factual" : c < 70 ? "Natural" : "Expressive");

async function errText(r: Response) {
  try { const j = await r.json(); return j.detail ?? JSON.stringify(j); } catch { return `${r.status}`; }
}

export default function ProfilePage() {
  const [p, setP] = useState<Profile | null>(null);
  const [draft, setDraft] = useState({ harshness: 50, creativity: 30 });
  const [saved, setSaved] = useState<string | null>(null);
  const [key, setKey] = useState("");
  const [keyMsg, setKeyMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const load = useCallback(async () => {
    const r = await fetch(`${API_URL}/profile`);
    if (r.ok) { const d: Profile = await r.json(); setP(d); setDraft(d.grading); }
  }, []);
  useEffect(() => { load(); }, [load]);
  useEffect(() => { const t = setInterval(load, 10000); return () => clearInterval(t); }, [load]);   // worker status

  async function setOffline(v: "wait" | "cpu") {
    const r = await fetch(`${API_URL}/profile/processing`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ when_gpu_offline: v }),
    });
    if (r.ok) setP(await r.json());
  }

  // Save slider changes shortly after the user stops dragging.
  function change(k: "harshness" | "creativity", v: number) {
    const next = { ...draft, [k]: v };
    setDraft(next);
    setSaved(null);
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      const r = await fetch(`${API_URL}/profile/grading`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(next),
      });
      if (r.ok) { setP(await r.json()); setSaved("Saved — applies to the next stack you grade (or Re-grade)."); }
      else setSaved(`Couldn't save: ${await errText(r)}`);
    }, 400);
  }

  async function saveKey(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true); setKeyMsg(null);
    const r = await fetch(`${API_URL}/profile/api-key`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key }),
    });
    if (r.ok) { const d = await r.json(); setP(d); setKey(""); setKeyMsg({ ok: true, text: d.message ?? "Saved." }); }
    else setKeyMsg({ ok: false, text: await errText(r) });
    setBusy(false);
  }

  async function testKey() {
    setBusy(true);
    const r = await fetch(`${API_URL}/profile/api-key/test`, { method: "POST" });
    const d = r.ok ? await r.json() : { ok: false, message: await errText(r) };
    setKeyMsg({ ok: d.ok, text: d.message });
    setBusy(false);
  }

  async function removeKey() {
    if (!confirm("Remove your Claude API key from this server?")) return;
    const r = await fetch(`${API_URL}/profile/api-key`, { method: "DELETE" });
    if (r.ok) { setP(await r.json()); setKeyMsg({ ok: true, text: "Key removed." }); }
  }

  const th = p?.thresholds;
  return (
    <main className="home">
      <header className="topbar">
        <Link href="/" className="navlink">← Scan</Link>
        <h1>Profile</h1>
        <Link href="/gradebook" className="navlink">Gradebook</Link>
        <Link href="/course" className="navlink">Course files</Link>
      </header>
      <div className="home-body">
        <section className="card">
          <h2>Grading</h2>

          <label className="slider">
            <span className="slider-head"><b>Harshness</b><em>{harshLabel(draft.harshness)} · {draft.harshness}</em></span>
            <input type="range" min={0} max={100} step={5} value={draft.harshness}
                   onChange={(e) => change("harshness", Number(e.target.value))} />
            <span className="slider-ends"><small>Lenient</small><small>Strict</small></span>
          </label>
          <p className="hint">
            Moves the essay scoring thresholds and the feedback tone. Multiple choice is unaffected (right is right).
          </p>

          <label className="slider">
            <span className="slider-head"><b>Feedback creativity</b><em>{creativeLabel(draft.creativity)} · {draft.creativity}</em></span>
            <input type="range" min={0} max={100} step={5} value={draft.creativity}
                   onChange={(e) => change("creativity", Number(e.target.value))} />
            <span className="slider-ends"><small>Plain</small><small>Expressive</small></span>
          </label>
          <p className="hint">
            Current Claude models no longer accept a custom <i>temperature</i>, so this steers the feedback wording
            through instructions instead. It never changes scores.
          </p>
          {saved && <p className="hint">{saved}</p>}

          {th && (
            <details className="derived">
              <summary>What these settings do right now</summary>
              <ul>
                <li>Rubric level 1→4 spans similarity <b>{th.sim_lo}</b> → <b>{th.sim_hi}</b>; borderline levels shift by <b>{th.level_bias > 0 ? "+" : ""}{th.level_bias}</b></li>
                <li>A thesis counts as clear at similarity ≥ <b>{th.thesis_ok}</b></li>
                <li>Spelling/grammar levels 4 / 3 / 2 allow fewer than <b>{th.conv_rates.join(" / ")}</b> errors per 100 words</li>
                <li>Feedback tone: <i>{p?.tone}</i></li>
              </ul>
            </details>
          )}
        </section>

        <section className="card">
          <h2>Claude API key</h2>
          <p className="hint">
            Feedback paragraphs, and the rare de-identified OCR fallback, use <b>your own</b> Anthropic key, billed
            to your account. It's stored only on this server, is never shown again after saving, and is only ever
            sent to Anthropic. Without a key, grading still works with template feedback. Create a key at{" "}
            <a href="https://console.anthropic.com/settings/keys" target="_blank" rel="noreferrer">console.anthropic.com</a>.
          </p>
          {p?.api_key.set ? (
            <div className="keyrow">
              <span className="kind kind-rubric">Saved · {p.api_key.hint}</span>
              {p.api_key.updated && <small className="hint">{new Date(p.api_key.updated * 1000).toLocaleDateString()}</small>}
              <button className="secondary small" disabled={busy} onClick={testKey}>Test</button>
              <button className="danger small" disabled={busy} onClick={removeKey}>Remove</button>
            </div>
          ) : (
            <p className="hint"><span className="kind kind-unknown">No key saved</span></p>
          )}
          <form className="keyform" onSubmit={saveKey}>
            <input type="password" autoComplete="off" spellCheck={false} placeholder={p?.api_key.set ? "Replace with a new key" : "sk-ant-…"}
                   value={key} onChange={(e) => setKey(e.target.value)} />
            <button className="primary" disabled={busy || key.trim().length < 20}>{busy ? "Checking…" : "Save key"}</button>
          </form>
          {keyMsg && <p className={keyMsg.ok ? "hint" : "error-text"}>{keyMsg.text}</p>}
        </section>

        {p?.worker.enabled && (
          <section className="card">
            <h2>
              GPU worker
              <span className={`kind ${p.worker.online ? "kind-rubric" : "kind-unknown"}`}>
                {p.worker.online ? `Online · ${p.worker.name}` : "Offline"}
              </span>
            </h2>
            <p className="hint">
              Scanned pages are read on your laptop&apos;s GPU (~3 s/page) instead of this server&apos;s CPU (~35 s/page).
              Start it on the laptop with <code>start-gpu-worker.bat</code>.{" "}
              {p.worker.online && <>Using {p.worker.device}. </>}
              {(p.worker.queued > 0 || p.worker.in_progress > 0) &&
                <>{p.worker.queued} page(s) waiting, {p.worker.in_progress} being read. </>}
              {!p.worker.online && p.worker.last_seen && <>Last seen {new Date(p.worker.last_seen * 1000).toLocaleString()}. </>}
            </p>
            <p className="hint" style={{ marginBottom: 6 }}>When the laptop is offline:</p>
            <div className="seg">
              <button className={p.processing.when_gpu_offline === "wait" ? "on" : ""} onClick={() => setOffline("wait")}>
                Wait for it
              </button>
              <button className={p.processing.when_gpu_offline === "cpu" ? "on" : ""} onClick={() => setOffline("cpu")}>
                Read on this server (slow)
              </button>
            </div>
            <p className="hint">
              <i>Wait</i>: scan now, and the stack is read as soon as the worker connects. Runs are kept in memory, so
              don&apos;t restart the server in between.
            </p>
          </section>
        )}
      </div>
    </main>
  );
}
