"""Node 2b — is this paper's OCR usable? If not, fall back to Claude with a DE-IDENTIFIED copy.

Runs once per submission, right after the name split (so we know where the name is).

Quality check (deterministic, only for pages read by local OCR — text-layer pages are exact):
  * mean word confidence  < OCR_FALLBACK_MIN_CONF (0.80)  or
  * more than OCR_FALLBACK_MAX_WEAK (25%) of the read lines have confidence < 0.70  or
  * share of unknown words > OCR_FALLBACK_MAX_UNKNOWN    (alphabetic tokens ≥ 3 letters that are in
    neither the SymSpell English dictionary nor the course vocabulary; needs ≥ 8 such tokens)  or
  * almost nothing read at all.
Why 0.80 and the weak-line rule: TrOCR's decoder is a language model, so on rough handwriting it
writes plausible REAL words ("Korean feminism" for "Korean Peninsula"). Those pass the unknown-word
check, and a real handwritten essay scored 0.72 mean with nearly half its lines garbled.

Fallback (opt-in: OCR_FALLBACK=claude and USE_LLM=1; off by default):
  1. Build a PDF of just this student's pages from the rendered scans, with the NAME HEADER
     painted over (full page width; from the page top through any Period/Date/Class lines below the name), and every line local OCR detected outlined + numbered.
     Nothing else is sent: no name, no roster, no file name, no metadata.
     The copy is saved as jobs/<job>/redacted/<submission>.pdf so the teacher can see exactly what left.
  2. Claude transcribes each numbered line exactly as written (student misspellings preserved).
  3. The transcription replaces the local text; the word boxes stay the local ones, so the
     red-pen markup still lands in the right place.
If the fallback is off or unavailable, grading continues on the local OCR text with a warning.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

from app.config import settings
from app.nodes.common import current, emit, traced, union
from app.state import BBox, GraderState, Word

NAME_PAD = 0.015          # vertical padding (page fraction) around the name line when blanking it
NO_NAME_BAND = 0.12       # no name box found → blank the top 12% of the first page
MIN_TOKENS = 8
WEAK_LINE = 0.70          # a line read below this confidence is "shaky"
WEAK_ANSWER = 0.45        # …an answer-list line ("3) C", app/answer_sheet.py): its confidence is a 5-way
                          # choice between letters, so 0.6 is already a clear pick; below 0.45 is a toss-up
ALPHA_RE = re.compile(r"^[A-Za-z][a-z]{2,}$")

TRANSCRIBE_SYSTEM = (
    "You transcribe scanned student handwriting for a teacher's grading tool. "
    "Transcribe EXACTLY what the student wrote — keep their spelling mistakes, capitalization and punctuation; "
    "never correct, complete or improve anything. Write [?] for a word you cannot read. "
    "The blanked-out band at the top is intentionally removed; ignore it."
)

TRANSCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "description": "One entry per numbered box, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "description": "The number printed beside the box."},
                    "text": {"type": "string", "description": "Exactly what is written inside the box; '' if empty."},
                },
                "required": ["n", "text"],
                "additionalProperties": False,
            },
        },
        "missed": {
            "type": "array",
            "description": "Writing that is NOT inside any numbered box.",
            "items": {
                "type": "object",
                "properties": {
                    "after": {"type": "integer", "description": "Number of the box this text comes right after (0 = before box 1)."},
                    "text": {"type": "string"},
                },
                "required": ["after", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["lines", "missed"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------- quality
HEADER_LABELS = ("name", "per", "date", "dat", "class", "hour", "block", "teacher", "subject")
HEADER_REACH = 0.12       # header labels count if they sit within this far below the name line
HEADER_TOP = 0.30         # …and the name itself is in the top 30% of the page


def _name_band(sub: dict, words: list[Word] = ()) -> tuple[int, float, float]:
    """(page, y0, y1) of the full-width strip to blank out before anything goes to Claude.

    Usual paper layout is a Name / Period / Date header in the top-left: when the name is near the
    top, the strip runs from the top of the page down through the last header label below it
    (OCR often mangles them — "Period:" came back as "periodists" — so labels match by prefix)."""
    if sub.get("name_bbox") is None:
        return sub["pages"][0], 0.0, NO_NAME_BAND
    page = sub.get("name_page", sub["pages"][0])
    _, y0, _, y1 = sub["name_bbox"]
    if y0 < HEADER_TOP:
        # a label starts its line ("Period: 2"); "…the name on the paper…" in the essay is not a label
        firsts = {}
        for w in words:
            if w["page"] == page and (w["line_id"] not in firsts or w["bbox"][0] < firsts[w["line_id"]]["bbox"][0]):
                firsts[w["line_id"]] = w
        for w in sorted(firsts.values(), key=lambda w: w["bbox"][1]):   # top-down, so the reach chains label to label
            t = re.sub(r"[^a-z]", "", w["text"].lower())
            _, wy0, _, wy1 = w["bbox"]
            if w["page"] == page and y1 <= wy0 <= y1 + HEADER_REACH and t.startswith(HEADER_LABELS) and len(t) >= 3:
                y1 = max(y1, wy1)
        y0 = 0.0
    return page, max(0.0, y0 - NAME_PAD), min(1.0, y1 + NAME_PAD)


def _in_band(w: Word, band: tuple[int, float, float]) -> bool:
    p, y0, y1 = band
    cy = (w["bbox"][1] + w["bbox"][3]) / 2
    return w["page"] == p and y0 <= cy <= y1


def ocr_quality(words: list[Word], course_dir: str | None) -> dict:
    from app.nodes.spell_check_filter import _course_vocab, _symspell

    vocab = _course_vocab(course_dir)
    dictionary = _symspell().words
    tokens = [re.sub(r"[^A-Za-z]", "", w["text"]) for w in words]
    alpha = [t.lower() for t in tokens if ALPHA_RE.match(t) or (t.isupper() and len(t) >= 3)]
    unknown = [t for t in alpha if t not in dictionary and t not in vocab and t.rstrip("s") not in dictionary]
    conf = sum(w["confidence"] for w in words) / len(words) if words else 0.0
    q = {
        "words": len(words),
        "mean_confidence": round(conf, 3),
        "unknown_share": round(len(unknown) / len(alpha), 3) if alpha else 0.0,
        "checked_tokens": len(alpha),
    }
    reasons = []
    if len(words) < 3:
        reasons.append("almost nothing was read")
    if words and conf < settings.ocr_fallback_min_conf:
        reasons.append(f"mean confidence {conf:.2f} < {settings.ocr_fallback_min_conf}")
    if len(alpha) >= MIN_TOKENS and q["unknown_share"] > settings.ocr_fallback_max_unknown:
        reasons.append(f"{q['unknown_share']:.0%} of words aren't English/course words")
    lines: dict[str, list[float]] = {}
    for w in words:
        lines.setdefault(w.get("line_id", ""), []).append(w["confidence"])
    weak = sum(1 for lid, c in lines.items()
               if min(c) < WEAK_ANSWER or (":mc:" not in lid and sum(c) / len(c) < WEAK_LINE)) / len(lines) if lines else 0.0
    q["weak_line_share"] = round(weak, 3)
    if len(lines) >= 4 and weak > settings.ocr_fallback_max_weak:
        reasons.append(f"{weak:.0%} of lines were read with low confidence")
    q["reasons"] = reasons
    return q


# ---------------------------------------------------------------------------- redacted copy
def _lines(words: list[Word]) -> list[tuple[str, int, BBox, list[Word]]]:
    """[(line_id, page, line_bbox, words)] in reading order."""
    by_line: dict[str, list[Word]] = {}
    for w in words:
        by_line.setdefault(w["line_id"], []).append(w)
    out = [(lid, ws[0]["page"], union([w["bbox"] for w in ws]), ws) for lid, ws in by_line.items()]
    out.sort(key=lambda x: (x[1], round(x[2][1], 3), x[2][0]))
    return out


def build_redacted_pdf(state: GraderState, sub: dict, lines, band, out_path: Path) -> Path:
    """Student's pages, name line painted over, OCR lines outlined + numbered."""
    import pymupdf

    pages = {p["page_index"]: p for p in state["pages"]}
    doc = pymupdf.open()
    numbered = {i + 1: ln for i, ln in enumerate(lines)}
    for p in sub["pages"]:
        info = pages[p]
        W, H = info["width_px"] * 72 / settings.render_dpi, info["height_px"] * 72 / settings.render_dpi
        page = doc.new_page(width=W, height=H)
        page.insert_image(page.rect, filename=info["image_path"])
        bp, y0, y1 = band
        if bp == p:  # the de-identification: blank the full-width name band
            page.draw_rect(pymupdf.Rect(0, y0 * H, W, y1 * H), color=(0, 0, 0), fill=(0, 0, 0))
        for n, (_, lp, (a, b, c, d), _) in numbered.items():
            if lp != p:
                continue
            r = pymupdf.Rect(a * W - 2, b * H - 2, c * W + 2, d * H + 2)
            page.draw_rect(r, color=(0.1, 0.35, 0.9), width=0.6)
            page.insert_text((max(1, r.x0 - 14), r.y0 + 8), str(n), fontsize=7, color=(0.1, 0.35, 0.9))
    doc.set_metadata({})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path, garbage=4, deflate=True)
    doc.close()
    return out_path


# ---------------------------------------------------------------------------- applying the transcript
def apply_transcript(result: dict, lines) -> list[Word]:
    """Claude's per-line text laid onto local line/word boxes → replacement Words."""
    from app.ocr_local import split_line

    out: list[Word] = []
    text_of = {int(x["n"]): x["text"] for x in result.get("lines", [])}
    missed: dict[int, list[str]] = {}
    for m in result.get("missed", []):
        missed.setdefault(int(m["after"]), []).append(m["text"])

    def add(text: str, page: int, line_id: str, lbox: BBox, boxes: list[BBox]) -> None:
        for t, bb in split_line(text, boxes, lbox):
            out.append({"index": 0, "page": page, "text": t, "bbox": bb, "confidence": 0.97, "line_id": line_id})

    for n, (lid, p, lbox, ws) in enumerate(lines, start=1):
        if n == 1 and 0 in missed:  # text above the first box: put it just above it
            h = lbox[3] - lbox[1]
            for k, t in enumerate(missed[0]):
                box = (lbox[0], max(0.0, lbox[1] - h * (len(missed[0]) - k)), lbox[2], lbox[1] - h * (len(missed[0]) - k - 1))
                add(t, p, f"{lid}:m0.{k}", box, [])
        add(text_of.get(n, ""), p, lid, lbox, sorted((w["bbox"] for w in ws), key=lambda b: b[0]))
        h = lbox[3] - lbox[1]
        for k, t in enumerate(missed.get(n, [])):  # untranscribed-by-OCR text: a synthetic line below
            box = (lbox[0], min(1.0, lbox[3] + h * k), lbox[2], min(1.0, lbox[3] + h * (k + 1)))
            add(t, p, f"{lid}:m{k}", box, [])
    return out


def _transcribe(pdf: Path, n_lines: int) -> dict | None:
    from app.llm import claude_json

    data = base64.standard_b64encode(pdf.read_bytes()).decode()
    return claude_json(
        system=TRANSCRIBE_SYSTEM,
        content=[
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}},
            {"type": "text", "text": f"Transcribe the text inside each of the {n_lines} numbered blue boxes, "
                                     "then list any handwriting that is outside every box."},
        ],
        schema=TRANSCRIBE_SCHEMA,
        purpose="OCR fallback (keeping local OCR text)",
        model=settings.ocr_fallback_model,
        effort="medium",
        max_tokens=16000,
    )


@traced("verify_ocr")
def verify_ocr(state: GraderState) -> dict:
    sub = current(state)
    sid = sub["submission_id"]
    if state.get("regrade"):                          # re-grade: the words were checked last time
        return {}
    pages = set(sub["pages"])
    mine = [w for w in state["words"] if w["page"] in pages]
    band = _name_band(sub, mine)
    body = [w for w in mine if not _in_band(w, band)]

    # Text-layer words come back with confidence exactly 1.0 — those pages need no check.
    local = [w for w in body if w["confidence"] < 1.0]
    if not local and body:
        return {}
    q = ocr_quality(body, state.get("course_dir"))
    patch: dict = {"ocr_quality": q, "ocr_source": "local"}
    if not q["reasons"]:
        emit({"type": "log", "message": f"{sid}: local OCR ok (conf {q['mean_confidence']:.2f}, "
                                        f"{q['unknown_share']:.0%} unknown words)"})
        return {"submissions": {sid: patch}}

    why = "; ".join(q["reasons"])
    if settings.ocr_fallback != "claude" or not settings.use_llm:
        emit({"type": "log", "level": "warn", "message": f"{sid}: OCR looks unreliable ({why}); fallback is off — grading local text"})
        return {"submissions": {sid: patch}}

    lines = _lines(body)
    if not lines:  # nothing detected at all: let Claude read the whole (redacted) page
        lines = [(f"{p}:all", p, (0.05, 0.05 if p != band[0] else band[2], 0.95, 0.95), []) for p in sorted(pages)]
    pdf = build_redacted_pdf(state, sub, lines, band, settings.jobs_dir / state["job_id"] / "redacted" / f"{sid}.pdf")
    url = f"{settings.public_base_url}/files/{state['job_id']}/redacted/{sid}.pdf"
    emit({"type": "log", "level": "warn", "message": f"{sid}: OCR looks unreliable ({why}) — sending a de-identified copy "
                                                      f"to Claude to transcribe: {url}"})
    result = _transcribe(pdf, len(lines))
    if not result:
        return {"submissions": {sid: patch}}

    new_words = apply_transcript(result, lines)
    keep = [w for w in state["words"] if w["page"] not in pages or _in_band(w, band)]
    words = sorted(keep + new_words, key=lambda w: w["page"])  # stable: band words stay first on their page
    for i, w in enumerate(words):
        w["index"] = i
    patch.update(ocr_source="claude", redacted_pdf_url=url)
    emit({"type": "log", "message": f"{sid}: Claude transcribed {len(new_words)} words"})
    emit({"type": "submission", "submission": {"submission_id": sid, **patch}})
    return {"words": words, "submissions": {sid: patch}}
