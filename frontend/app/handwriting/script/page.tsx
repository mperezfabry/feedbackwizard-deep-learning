"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/lib/useGradingStream";

/** Printable handwriting script: students copy it, one line per ruled line, to train their model. */
export default function ScriptPage() {
  const [lines, setLines] = useState<string[] | null>(null);
  const [version, setVersion] = useState<number | null>(null);
  useEffect(() => {
    fetch(`${API_URL}/handwriting`).then((r) => r.json()).then((d) => { setLines(d.script); setVersion(d.script_version); })
      .catch(() => setLines([]));
  }, []);
  return (
    <main className="script-page">
      <header>
        <h1>Handwriting sample</h1>
        <button className="secondary no-print" onClick={() => window.print()}>Print</button>
      </header>
      <ol className="script-steps">
        <li>On ruled paper, write <b>Name</b>, <b>Period</b> and <b>Date</b> at the top, like any assignment.</li>
        <li>Copy each line below onto <b>its own ruled line</b>, in your normal handwriting. Don&apos;t skip lines.</li>
        <li>Copy the misspelled words near the end <b>exactly as shown</b>. They&apos;re there on purpose.</li>
      </ol>
      <div className="script-lines">
        {lines?.map((l, i) => <p key={i}>{l}</p>)}
      </div>
      {version != null && <p className="script-foot">FeedbackWizard handwriting script v{version} · {lines?.length} lines</p>}
    </main>
  );
}
