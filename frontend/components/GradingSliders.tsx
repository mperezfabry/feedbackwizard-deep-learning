"use client";

import { useEffect, useRef, useState } from "react";
import { API_URL } from "@/lib/useGradingStream";

type G = { harshness: number; creativity: number };

const harshLabel = (h: number) => (h < 25 ? "Gentle" : h < 45 ? "Lenient" : h <= 55 ? "Balanced" : h < 85 ? "Strict" : "Very strict");
const creativeLabel = (c: number) => (c < 25 ? "Plain" : c < 70 ? "Natural" : "Expressive");

/** Harshness + feedback creativity, saved to the profile as you drag. Used on the scan screen and
 *  beside a finished run (with Re-grade). Same settings as the Profile page. */
export function GradingSliders({ onRegrade, regrading, used }: {
  onRegrade?: () => void;        // shown when given: "Re-grade with these settings"
  regrading?: boolean;
  used?: G | null;               // the settings the open run was graded with
}) {
  const [g, setG] = useState<G | null>(null);
  const [saved, setSaved] = useState(true);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/profile`).then((r) => (r.ok ? r.json() : null)).then((d) => d && setG(d.grading)).catch(() => {});
  }, []);

  function change(k: keyof G, v: number) {
    if (!g) return;
    const next = { ...g, [k]: v };
    setG(next);
    setSaved(false);
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      const r = await fetch(`${API_URL}/profile/grading`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(next),
      });
      setSaved(r.ok);
    }, 350);
  }

  if (!g) return null;
  const changed = used && (used.harshness !== g.harshness || used.creativity !== g.creativity);
  return (
    <section className="sliders-card">
      <h3>Grading <small>{saved ? "saved" : "saving…"}</small></h3>
      <label className="slider">
        <span className="slider-head"><b>Harshness</b><em>{harshLabel(g.harshness)} · {g.harshness}</em></span>
        <input type="range" min={0} max={100} step={5} value={g.harshness}
               onChange={(e) => change("harshness", Number(e.target.value))} />
      </label>
      <label className="slider">
        <span className="slider-head"><b>Feedback creativity</b><em>{creativeLabel(g.creativity)} · {g.creativity}</em></span>
        <input type="range" min={0} max={100} step={5} value={g.creativity}
               onChange={(e) => change("creativity", Number(e.target.value))} />
      </label>
      {onRegrade && (
        <>
          <button className={changed ? "primary" : "secondary"} disabled={regrading || !saved} onClick={onRegrade}>
            {regrading ? "Starting…" : "↻ Re-grade with these settings"}
          </button>
          <p className="hint">
            {used && <>This run used harshness {used.harshness}, creativity {used.creativity}. </>}
            Re-grade reuses the OCR, names and assignments; only spelling, scoring and feedback run again.
          </p>
        </>
      )}
    </section>
  );
}
