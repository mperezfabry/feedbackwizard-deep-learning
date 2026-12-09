"use client";

import type { Annotation, BBox } from "@/lib/types";

/**
 * SVG "red pen" overlay for one page. Coordinates are in image pixels: normalized bboxes are
 * scaled by the page's width/height; 1 unit (u) = 0.1% of the page width, so sizes don't depend
 * on the scan's resolution.
 *
 * Two passes:
 *   1. MARKS (underlines, circles, crosses, highlights) are drawn where the words are.
 *   2. LABELS ("sp.", "C", "Thesis?", "Completion 3/4", standard codes) are laid out together:
 *      each wants a spot next to its mark; if that spot overlaps a label already placed, it slides
 *      down (then up) in small steps until it's clear, and a thin leader line ties it back to its
 *      mark. Labels for the same sentence are merged into one. Each label sits on a white tag so it
 *      stays readable over the student's writing.
 */
const FONT = 34;          // label size (u)
const STROKE = 5;         // pen width (u)
export const GUTTER = 300; // u: margin labels (thesis, rubric levels, standards) go in a gutter right of the paper

type Tone = "red" | "green" | "blue";
interface Label {
  key: string; text: string; tone: Tone;
  x: number; y: number;                 // desired baseline position
  anchor: "start" | "end";
  ax: number; ay: number;               // the mark it belongs to (leader line target)
  title?: string;
  gutter?: boolean;                     // lives in the gutter right of the paper
  bare?: boolean;                       // pen mark only (no tag): ✓ / correct letter on answer lists
}

export function MarkupLayer({
  annotations, width, height, focusBox,
}: {
  annotations: Annotation[];
  width: number;
  height: number;
  focusBox?: BBox | null; // HITL: pulse around the region the teacher is asked about
}) {
  const u = width / 1000;
  const px = (b: BBox): [number, number, number, number] => [b[0] * width, b[1] * height, b[2] * width, b[3] * height];

  // ---- pass 1: marks + label requests ---------------------------------------------------------
  const labels: Label[] = [];
  const merged = new Map<string, Label>();          // same sentence → one combined label
  const want = (l: Label, mergeKey?: string) => {
    if (!l.text) return;
    if (mergeKey && merged.has(mergeKey)) {
      const m = merged.get(mergeKey)!;
      m.text += ` · ${l.text}`;
      m.title = [m.title, l.title].filter(Boolean).join("\n");
      return;
    }
    labels.push(l);
    if (mergeKey) merged.set(mergeKey, l);
  };

  const marks = annotations.map((a) => {
    const boxes = a.boxes.map(px);
    const [x0, y0, x1, y1] = boxes[0];
    const last = boxes[boxes.length - 1];
    const cy = (y0 + y1) / 2;
    const base = { key: a.id, title: a.detail ?? a.label };
    switch (a.kind) {
      case "misspelling":
        want({ ...base, text: a.label, tone: "red", x: x1 + 4 * u, y: y0 - 4 * u, anchor: "start", ax: x1, ay: y0 });
        break;
      case "mcq_correct":
      case "mcq_incorrect":
        want({ ...base, text: a.label, tone: a.kind === "mcq_correct" ? "green" : "red", x: x1 + 16 * u, y: cy + 10 * u,
               anchor: "start", ax: x1 + 6 * u, ay: cy, bare: true });
        break;
      case "thesis_weak":
      case "thesis_strong":
      case "highlight":
        // in the gutter right of the paper, level with the first line of the highlighted sentence
        want({ ...base, text: a.label, tone: a.kind === "thesis_weak" ? "red" : a.kind === "thesis_strong" ? "green" : "blue",
               x: width + 14 * u, y: cy + 12 * u, anchor: "start", ax: Math.max(x1, last[2]), ay: cy, gutter: true },
             `hl:${boxes.map((b) => b.map(Math.round).join(",")).join(";")}`);
        break;
      case "margin_note":
        want({ ...base, text: a.label, tone: "blue", x: width + 14 * u, y: cy + 12 * u, anchor: "start", ax: width, ay: cy,
               gutter: true });
        break;
    }
    return (
      <g key={a.id} className={`ann ann-${a.kind}`}>
        <title>{a.detail ?? a.label}</title>
        {boxes.map((b, i) => <Mark key={i} kind={a.kind} box={b} u={u} />)}
        {a.kind === "margin_note" && (
          <path d={`M ${22 * u} ${y0} q ${-10 * u} ${(last[3] - y0) / 2} 0 ${last[3] - y0}`}
                pathLength={1} className="pen blue" strokeWidth={STROKE * u} />
        )}
      </g>
    );
  });

  // ---- pass 2: lay labels out without overlaps --------------------------------------------------
  const FS = FONT * u, PX = 8 * u, PY = 6 * u;
  const sizes = (l: Label) => (l.bare ? { fs: FS * 1.1, padX: 1 * u, padY: 0 } : { fs: FS, padX: PX, padY: PY });
  const placed: { x0: number; y0: number; x1: number; y1: number }[] = [];
  const boxOf = (l: Label, y: number) => {
    const { fs, padX, padY } = sizes(l);
    const w = textWidth(l.text) * fs + 2 * padX;
    const x0 = l.anchor === "end" ? l.x - w + padX : l.x - padX;
    const right = l.gutter ? width + GUTTER * u : width;
    const cx0 = Math.max(2 * u, Math.min(right - w - 2 * u, x0));       // keep on the page / in the gutter
    return { x0: cx0, y0: y - fs * 0.85 - padY, x1: cx0 + w, y1: y + fs * 0.3 + padY };
  };
  const hits = (b: { x0: number; y0: number; x1: number; y1: number }) =>
    placed.some((p) => b.x0 < p.x1 && b.x1 > p.x0 && b.y0 < p.y1 && b.y1 > p.y0);

  const laidOut = labels
    .sort((a, b) => a.y - b.y || a.x - b.x)
    .map((l) => {
      const step = sizes(l).fs * 0.6;
      let y = l.y, b = boxOf(l, y);
      // bare marks (✓ / the right letter) belong to exactly one answer line: they stay put, and
      // tagged labels steer around them
      for (let i = 1; !l.bare && hits(b) && i <= 24; i++) {       // try below, then above, alternating
        y = l.y + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * step;
        b = boxOf(l, y);
      }
      placed.push(b);
      const moved = Math.abs(y - l.y) > 1 || !!l.gutter;          // gutter labels always point at their line
      return { l, b, y, moved };
    });

  return (
    <svg className="markup" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
      {marks}
      {laidOut.map(({ l, b, y, moved }) => (
        <g key={`lbl-${l.key}`} className="ann label">
          {l.title && <title>{l.title}</title>}
          {moved && (
            <line x1={l.ax < b.x0 ? b.x0 : l.ax > b.x1 ? b.x1 : (b.x0 + b.x1) / 2} y1={(b.y0 + b.y1) / 2} x2={l.ax} y2={l.ay}
                  className={`leader ${l.tone}`} strokeWidth={2 * u} />
          )}
          {!l.bare && <rect x={b.x0} y={b.y0} width={b.x1 - b.x0} height={b.y1 - b.y0} rx={8 * u} className={`tag tag-${l.tone}`} strokeWidth={2 * u} />}
          <text x={b.x0 + sizes(l).padX} y={y} className={`hand ${l.tone}`} fontSize={sizes(l).fs}>{l.text}</text>
        </g>
      ))}
      {focusBox && (
        <rect
          className="focus-pulse"
          x={focusBox[0] * width - 8 * u} y={focusBox[1] * height - 8 * u}
          width={(focusBox[2] - focusBox[0]) * width + 16 * u} height={(focusBox[3] - focusBox[1]) * height + 16 * u}
          rx={6 * u}
        />
      )}
    </svg>
  );
}

/** Rough width of handwritten-font text in ems (good enough for collision boxes). */
function textWidth(s: string) {
  let w = 0;
  for (const ch of s) w += /[A-Z0-9]/.test(ch) ? 0.62 : /[.,:;' ·]/.test(ch) ? 0.3 : ch === "✓" ? 0.9 : 0.5;
  return w;
}

function wavy(x0: number, x1: number, y: number, amp: number) {
  const step = amp * 2.4;
  let d = `M ${x0} ${y}`;
  for (let x = x0, up = true; x < x1; x += step, up = !up) {
    d += ` Q ${x + step / 2} ${y + (up ? -amp : amp)} ${Math.min(x + step, x1)} ${y}`;
  }
  return d;
}

function Mark({ kind, box: [x0, y0, x1, y1], u }: { kind: Annotation["kind"]; box: [number, number, number, number]; u: number }) {
  const w = x1 - x0, h = y1 - y0, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const pen = { pathLength: 1 } as const;
  switch (kind) {
    case "misspelling":
      return <path d={wavy(x0, x1, y1 + 4 * u, 5 * u)} {...pen} className="pen red" strokeWidth={STROKE * u} />;
    case "ocr_suspect":
      return <line x1={x0} x2={x1} y1={y1 + 3 * u} y2={y1 + 3 * u} className="dotted" strokeWidth={3 * u} />;
    case "mcq_correct":
      return <ellipse cx={cx} cy={cy} rx={w * 0.6 + 9 * u} ry={h * 0.55 + 5 * u} {...pen} className="pen green" strokeWidth={STROKE * u} />;
    case "mcq_incorrect":
      return (
        <path d={`M ${x0 - 5 * u} ${y0 - 4 * u} L ${x1 + 5 * u} ${y1 + 4 * u} M ${x1 + 5 * u} ${y0 - 4 * u} L ${x0 - 5 * u} ${y1 + 4 * u}`}
              {...pen} className="pen red" strokeWidth={(STROKE + 1) * u} />
      );
    case "mcq_answer":
      return <ellipse cx={cx} cy={cy} rx={w * 0.6 + 9 * u} ry={h * 0.55 + 5 * u} className="dashed green" strokeWidth={4 * u} />;
    case "thesis_weak":
    case "thesis_strong":
    case "highlight": {
      const cls = kind === "thesis_weak" ? "hl-yellow" : kind === "thesis_strong" ? "hl-green" : "hl-blue";
      return <rect x={x0 - 3 * u} y={y0} width={w + 6 * u} height={h} rx={4 * u} className={`hl ${cls}`} />;
    }
    case "name_field":
      return <rect x={x0 - 6 * u} y={y0 - 6 * u} width={w + 12 * u} height={h + 12 * u} rx={6 * u} className="name-box" strokeWidth={3 * u} />;
    default:
      return null;
  }
}
