"use client";

import { useEffect, useMemo, useRef } from "react";
import type { Annotation, BBox, PageInfo } from "@/lib/types";
import { MarkupLayer } from "./MarkupLayer";

/**
 * Scrollable stack of scanned pages, each with a live SVG markup overlay.
 * Auto-follows the newest annotation (or the HITL focus region) so a demo
 * audience always sees the pen moving.
 */
export function ScanCanvas({
  pages, annotations, focus, follow = true,
}: {
  pages: PageInfo[];
  annotations: Annotation[];
  focus?: { page: number; bbox: BBox | null } | null;
  follow?: boolean;
}) {
  const pageRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const byPage = useMemo(() => {
    const m: Record<number, Annotation[]> = {};
    for (const a of annotations) (m[a.page] ??= []).push(a);
    return m;
  }, [annotations]);

  const latest = annotations[annotations.length - 1];
  const target = focus ?? (latest ? { page: latest.page, bbox: latest.boxes[0] } : null);

  useEffect(() => {
    if (!follow || !target) return;
    const el = pageRefs.current[target.page];
    if (!el) return;
    const y = target.bbox ? target.bbox[1] * el.clientHeight : 0;
    el.parentElement?.scrollTo({ top: el.offsetTop + y - 200, behavior: "smooth" });
  }, [follow, target?.page, target?.bbox?.[1]]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!pages.length) {
    return <div className="canvas empty">Upload a scanned PDF to begin.</div>;
  }

  return (
    <div className="canvas">
      {pages.map((p) => (
        <div
          key={p.page_index}
          className="page"
          ref={(el) => { pageRefs.current[p.page_index] = el; }}
          style={{ aspectRatio: `${p.width_px} / ${p.height_px}` }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={p.image_url} alt={`Page ${p.page_index + 1}`} draggable={false} />
          <MarkupLayer
            annotations={byPage[p.page_index] ?? []}
            width={p.width_px}
            height={p.height_px}
            focusBox={focus?.page === p.page_index ? focus.bbox : null}
          />
          <span className="page-num">p. {p.page_index + 1}</span>
        </div>
      ))}
    </div>
  );
}
