"use client";

import { useEffect, useRef, useState } from "react";

const MAX_SIDE = 2400;   // px — plenty for OCR, keeps a 30-page stack upload small

interface Shot { id: string; blob: Blob; url: string; name: string }

/** Decode through an <img>: browsers apply the photo's EXIF rotation there (CSS image-orientation:
 *  from-image is the default). createImageBitmap's imageOrientation option is ignored by some mobile
 *  browsers, which made portrait photos arrive sideways. The server also checks orientation. */
function decode(file: File): Promise<HTMLImageElement> {
  return new Promise((ok, fail) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); ok(img); };
    img.onerror = () => { URL.revokeObjectURL(url); fail(new Error("decode failed")); };
    img.src = url;
  });
}

/** Downscale a phone photo to an upright JPEG in the browser. */
export async function shrink(file: File): Promise<Blob> {
  try {
    const img = await decode(file);
    const w = img.naturalWidth, h = img.naturalHeight;   // already EXIF-rotated
    const s = Math.min(1, MAX_SIDE / Math.max(w, h));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * s);
    canvas.height = Math.round(h * s);
    canvas.getContext("2d")!.drawImage(img, 0, 0, canvas.width, canvas.height);
    return await new Promise<Blob>((ok, fail) =>
      canvas.toBlob((b) => (b ? ok(b) : fail(new Error("encode failed"))), "image/jpeg", 0.88));
  } catch {
    return file; // undecodable here (e.g. HEIC on desktop) — let the server try
  }
}

/**
 * Phone-first capture: "Take photo" opens the native camera (best quality, works over plain HTTP too);
 * tap it once per page. Pages can be reordered/removed, then "Grade" uploads the stack.
 * A PDF (e.g. from a scanner) can be chosen instead of photos.
 */
export function ScanCapture({ onGrade, busy }: { onGrade: (files: Blob[] | File[], stepMode: boolean) => void; busy: boolean }) {
  const [shots, setShots] = useState<Shot[]>([]);
  const [working, setWorking] = useState(0);
  const [stepMode, setStepMode] = useState(true);
  const camRef = useRef<HTMLInputElement>(null);
  const pickRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    try { const v = localStorage.getItem("fw.stepMode"); if (v !== null) setStepMode(v === "1"); } catch {}
  }, []);
  const setStep = (v: boolean) => { setStepMode(v); try { localStorage.setItem("fw.stepMode", v ? "1" : "0"); } catch {} };

  async function add(list: FileList | null) {
    if (!list?.length) return;
    const files = Array.from(list);
    const pdf = files.find((f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf"));
    if (pdf) {
      if (shots.length && !confirm("Grade this PDF instead of the photos taken so far?")) return;
      onGrade([pdf], stepMode);
      return;
    }
    setWorking((n) => n + files.length);
    for (const f of files) {
      const blob = await shrink(f);
      setShots((s) => [...s, { id: crypto.randomUUID(), blob, url: URL.createObjectURL(blob), name: f.name }]);
      setWorking((n) => n - 1);
    }
  }

  function move(i: number, d: -1 | 1) {
    setShots((s) => {
      const j = i + d;
      if (j < 0 || j >= s.length) return s;
      const n = s.slice();
      [n[i], n[j]] = [n[j], n[i]];
      return n;
    });
  }

  function remove(i: number) {
    setShots((s) => { URL.revokeObjectURL(s[i].url); return s.filter((_, k) => k !== i); });
  }

  return (
    <section className="capture card">
      <h2>Scan a stack</h2>
      <p className="hint">Photograph each page flat on a darker surface, filling most of the frame. Page edges are found and straightened automatically.</p>

      <div className="capture-actions">
        <button className="primary big" onClick={() => camRef.current?.click()} disabled={busy}>📷 Take photo</button>
        <button className="secondary" onClick={() => pickRef.current?.click()} disabled={busy}>Add photos / PDF</button>
        <input ref={camRef} type="file" accept="image/*" capture="environment" hidden
               onChange={(e) => { add(e.target.files); e.target.value = ""; }} />
        <input ref={pickRef} type="file" accept="image/*,application/pdf" multiple hidden
               onChange={(e) => { add(e.target.files); e.target.value = ""; }} />
      </div>

      {(shots.length > 0 || working > 0) && (
        <ol className="thumbs">
          {shots.map((s, i) => (
            <li key={s.id}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={s.url} alt={`Page ${i + 1}`} />
              <span className="num">{i + 1}</span>
              <div className="thumb-tools">
                <button onClick={() => move(i, -1)} disabled={i === 0} aria-label="Move earlier">◀</button>
                <button onClick={() => remove(i)} aria-label="Remove page">✕</button>
                <button onClick={() => move(i, 1)} disabled={i === shots.length - 1} aria-label="Move later">▶</button>
              </div>
            </li>
          ))}
          {Array.from({ length: working }, (_, i) => <li key={`w${i}`} className="processing">…</li>)}
        </ol>
      )}

      <label className="check">
        <input type="checkbox" checked={stepMode} onChange={(e) => setStep(e.target.checked)} />
        Testing: approve each pipeline step
      </label>

      <div className="capture-go">
        {shots.length > 0 && (
          <button className="secondary" onClick={() => { shots.forEach((s) => URL.revokeObjectURL(s.url)); setShots([]); }} disabled={busy}>
            Discard
          </button>
        )}
        <button className="primary big" disabled={!shots.length || working > 0 || busy}
                onClick={() => onGrade(shots.map((s) => s.blob), stepMode)}>
          {busy ? "Uploading…" : `Grade ${shots.length || ""} page${shots.length === 1 ? "" : "s"}`}
        </button>
      </div>
    </section>
  );
}
