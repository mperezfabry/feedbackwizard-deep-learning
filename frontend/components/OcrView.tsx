"use client";

import { useEffect, useMemo, useState } from "react";
import type { OcrResponse, OcrWord } from "@/lib/types";
import { API_URL } from "@/lib/useGradingStream";

const confClass = (c: number) => (c >= 0.9 ? "hi" : c >= 0.6 ? "mid" : "lo");

/**
 * Original scan (left, every OCR word box outlined and coloured by confidence) next to what the OCR
 * read (right, each word placed at its box). Hover/tap a word on either side to pair them up.
 * "Lines" mode shows the plain text per line instead — easier to proofread.
 */
export function OcrView({ jobId, refreshKey }: { jobId: string; refreshKey: unknown }) {
  const [data, setData] = useState<OcrResponse | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [mode, setMode] = useState<"layout" | "lines">("layout");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    fetch(`${API_URL}/jobs/${jobId}/ocr`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: OcrResponse) => { if (live) { setData(d); setErr(null); } })
      .catch((e) => live && setErr(String(e.message ?? e)));
    return () => { live = false; };
  }, [jobId, refreshKey]);

  const byPage = useMemo(() => {
    const m: Record<number, OcrWord[]> = {};
    for (const w of data?.words ?? []) (m[w.page] ??= []).push(w);
    return m;
  }, [data]);

  if (err) return <div className="canvas empty">OCR not available: {err}</div>;
  if (!data || !data.words.length) return <div className="canvas empty">No OCR yet — approve the OCR step first.</div>;

  const hw = hover !== null ? data.words.find((w) => w.index === hover) : null;
  const mean = data.words.reduce((a, w) => a + w.confidence, 0) / data.words.length;

  return (
    <div className="canvas ocr">
      <div className="ocr-bar">
        <span>{data.words.length} words · mean confidence {(mean * 100).toFixed(0)}%</span>
        <span className="legend"><i className="hi" /> ≥90% <i className="mid" /> 60–90% <i className="lo" /> &lt;60%</span>
        <span className="seg">
          <button className={mode === "layout" ? "on" : ""} onClick={() => setMode("layout")}>Layout</button>
          <button className={mode === "lines" ? "on" : ""} onClick={() => setMode("lines")}>Lines</button>
        </span>
      </div>
      {data.submissions.map((s) => (
        <div key={s.submission_id} className="ocr-sub">
          <b>{s.student_name ?? s.raw_name ?? s.submission_id}</b> · pages {s.pages.map((p) => p + 1).join(", ")}
          {s.ocr_source && <> · read by <b>{s.ocr_source === "claude" ? "Claude (fallback)" : s.ocr_personal ? "their handwriting model" : "local OCR"}</b></>}
          {s.ocr_personal && (
            <span className="personal-gain">
              {" "}· {s.ocr_personal.lines} handwritten lines re-read: confidence{" "}
              <b>{(s.ocr_personal.confidence_before * 100).toFixed(0)}%</b> generic →{" "}
              <b>{(s.ocr_personal.confidence_after * 100).toFixed(0)}%</b> personal
            </span>
          )}
          {s.ocr_quality && <> · conf {(s.ocr_quality.mean_confidence * 100).toFixed(0)}%, {(s.ocr_quality.unknown_share * 100).toFixed(0)}% unknown words</>}
          {!!s.ocr_quality?.reasons.length && <span className="warn-text"> — {s.ocr_quality.reasons.join("; ")}</span>}
          {s.redacted_pdf_url && <> · <a href={s.redacted_pdf_url} target="_blank" rel="noreferrer">copy sent to Claude</a></>}
        </div>
      ))}
      {hw && <div className="ocr-hover">“{hw.text}” · {(hw.confidence * 100).toFixed(0)}% · line {hw.line_id}</div>}

      {data.pages.map((p) => {
        const words = byPage[p.page_index] ?? [];
        const ratio = p.height_px / p.width_px;
        return (
          <div key={p.page_index} className="ocr-pair">
            <div className="page" style={{ aspectRatio: `${p.width_px} / ${p.height_px}` }}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={p.image_url} alt={`Page ${p.page_index + 1}`} draggable={false} />
              <svg className="markup" viewBox="0 0 1 1" preserveAspectRatio="none">
                {words.map((w) => (
                  <rect key={w.index} x={w.bbox[0]} y={w.bbox[1]} width={w.bbox[2] - w.bbox[0]} height={w.bbox[3] - w.bbox[1]}
                        className={`ocr-box ${confClass(w.confidence)} ${hover === w.index ? "on" : ""}`}
                        vectorEffect="non-scaling-stroke"
                        onMouseEnter={() => setHover(w.index)} onClick={() => setHover(w.index)} />
                ))}
              </svg>
              <span className="page-num">p. {p.page_index + 1}</span>
            </div>

            {mode === "layout" ? (
              <div className="page ocr-text" style={{ aspectRatio: `${p.width_px} / ${p.height_px}` }}>
                {words.map((w) => {
                  const h = (w.bbox[3] - w.bbox[1]) * ratio; // box height as a fraction of page WIDTH
                  return (
                    <span key={w.index}
                          className={`ocr-word ${confClass(w.confidence)} ${hover === w.index ? "on" : ""}`}
                          style={{
                            left: `${w.bbox[0] * 100}%`, top: `${w.bbox[1] * 100}%`,
                            width: `${(w.bbox[2] - w.bbox[0]) * 100}%`, height: `${(w.bbox[3] - w.bbox[1]) * 100}%`,
                            fontSize: `calc(${(h * 0.72).toFixed(4)} * 100cqw)`,
                          }}
                          onMouseEnter={() => setHover(w.index)} onClick={() => setHover(w.index)}>
                      {w.text}
                    </span>
                  );
                })}
                <span className="page-num">OCR p. {p.page_index + 1}</span>
              </div>
            ) : (
              <div className="page ocr-lines">
                {Object.entries(
                  words.reduce<Record<string, OcrWord[]>>((m, w) => { (m[w.line_id] ??= []).push(w); return m; }, {}),
                ).map(([lid, ws]) => (
                  <p key={lid}>
                    {ws.map((w) => (
                      <span key={w.index} className={`${confClass(w.confidence)} ${hover === w.index ? "on" : ""}`}
                            onMouseEnter={() => setHover(w.index)} onClick={() => setHover(w.index)}>
                        {w.text}{" "}
                      </span>
                    ))}
                  </p>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
