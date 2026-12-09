"""Node 4a — grade multiple choice against the answer-key lookup table. No ML.

Two input styles, tried in this order:

1. HANDWRITTEN PAIRS (primary): "1. A, 2. C, 3) D, 4-b ..." anywhere on the page(s).
   Parsed straight from the OCR words with regexes, so each answer letter keeps its
   own bounding box for the red pen. Tolerates "1.A" in one token or "1." "A" in two,
   lowercase letters, and a few handwriting/OCR confusions (8→B, 0→D).
   Used when pairs are found for at least half the questions in the key.

2. BUBBLE SHEET (fallback, OpenCV): grayscale → Otsu threshold → round, bubble-sized
   contours → rows by y → filled bubble = highest fill ratio. Expects the layout from
   scripts/make_answer_sheet.py (one column, N bubbles per question).
"""

from __future__ import annotations

import re

from app.nodes.common import ann_id, assignment, current, emit, emit_annotation, traced, union, words_for
from app.state import Annotation, BBox, GraderState, MCQItem, Word

LETTERS = "ABCDEFGH"
FILL_MIN = 0.45
FILL_MARGIN = 0.15

# OCR of handwritten capitals: common digit/letter confusions → intended letter.
LETTER_FIXES = {"8": "B", "0": "D", "€": "C", "(": "C"}
# "3.A" / "3)b" / "3A"; a digit look-alike ("3.8") only counts after a separator, so "10." isn't "1. 0".
ONE_TOKEN = re.compile(r"^\(?(\d{1,3})(?:\s*[.):\-]?\s*\(?([A-Ha-h€(])|[.):\-]\(?([80]))\)?[.,;:]?$")
NUM_TOKEN = re.compile(r"^\(?(\d{1,3})[.):\-]?$")
LETTER_TOKEN = re.compile(r"^[\-:]?\(?([A-Ha-h80€(])\)?[.,;:]?$")


def _letter(ch: str, n_choices: int) -> str | None:
    up = LETTER_FIXES.get(ch, ch.upper())
    return up if up in LETTERS[:n_choices] else None


# --------------------------------------------------------------------------- #
# 1. handwritten question/answer pairs
# --------------------------------------------------------------------------- #
def parse_written_answers(words: list[Word], key: dict[str, str], n_choices: int) -> dict[str, tuple[str, list[Word]]]:
    """Return {question: (letter, [words that made up the pair])}. First answer per question wins."""
    found: dict[str, tuple[str, list[Word]]] = {}
    i = 0
    while i < len(words):
        w = words[i]
        m = ONE_TOKEN.match(w["text"])
        if m:
            q, letter = m.group(1), _letter(m.group(2) or m.group(3), n_choices)
            if q in key and letter and q not in found:
                found[q] = (letter, [w])
            i += 1
            continue
        m = NUM_TOKEN.match(w["text"])
        if m and i + 1 < len(words) and words[i + 1]["page"] == w["page"]:
            m2 = LETTER_TOKEN.match(words[i + 1]["text"])
            q = m.group(1)
            if m2 and q in key and q not in found:
                letter = _letter(m2.group(1), n_choices)
                if letter:
                    found[q] = (letter, [w, words[i + 1]])
                    i += 2
                    continue
        i += 1
    return found


def count_written_pairs(words: list[Word], n_questions: int = 200) -> int:
    """Used by the classifier: how many 'N. X' pairs does this text contain?"""
    key = {str(i): "A" for i in range(1, n_questions + 1)}
    return len(parse_written_answers(words, key, 8))


# --------------------------------------------------------------------------- #
# 2. bubble sheet
# --------------------------------------------------------------------------- #
def _detect_bubble_rows(image_path: str, num_choices: int):
    import cv2
    import numpy as np

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    thresh = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bubbles = []
    min_d, max_d = W * 0.012, W * 0.05
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (min_d <= w <= max_d and 0.8 <= w / float(h) <= 1.2):
            continue
        mask = np.zeros(thresh.shape, dtype="uint8")
        cv2.drawContours(mask, [c], -1, 255, -1)
        fill = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask)) / max(cv2.countNonZero(mask), 1)
        bubbles.append({"bbox": (x / W, y / H, (x + w) / W, (y + h) / H), "cy": y + h / 2, "x": x, "h": h, "fill": fill})

    bubbles.sort(key=lambda b: b["cy"])
    rows, row = [], []
    for b in bubbles:
        if row and abs(b["cy"] - row[-1]["cy"]) > b["h"] * 0.6:
            rows.append(row)
            row = []
        row.append(b)
    if row:
        rows.append(row)
    return [sorted(r, key=lambda b: b["x"]) for r in rows if len(r) == num_choices]


def _grade_bubbles(state: GraderState, sub, key: dict[str, str], n_choices: int):
    """Yields (question, marked, page, marked_bbox, expected_bbox, fill)."""
    pages = {p["page_index"]: p for p in state["pages"]}
    rows = []
    for p in sub["pages"]:
        rows += [(p, r) for r in _detect_bubble_rows(pages[p]["image_path"], n_choices)]
    if len(rows) != len(key):
        emit({"type": "log", "level": "warn", "message": f"{sub['submission_id']}: found {len(rows)} bubble rows, key has {len(key)}"})
    for q, (page, row) in zip(sorted(key, key=int), rows):
        fills = sorted(((b["fill"], i) for i, b in enumerate(row)), reverse=True)
        top_fill, top_i = fills[0]
        runner = fills[1][0] if len(fills) > 1 else 0.0
        marked = LETTERS[top_i] if top_fill >= FILL_MIN and top_fill - runner >= FILL_MARGIN else None
        exp_i = LETTERS.index(key[q])
        yield q, marked, page, (row[top_i]["bbox"] if marked else None), (row[exp_i]["bbox"] if exp_i < len(row) else None), top_fill


# --------------------------------------------------------------------------- #
# node
# --------------------------------------------------------------------------- #
@traced("grade_multiple_choice")
def grade_multiple_choice(state: GraderState) -> dict:
    sub = current(state)
    sid = sub["submission_id"]
    spec = assignment(state, sub["assignment_id"])
    key: dict[str, str] = {str(q): a.upper() for q, a in spec["answer_key"].items()}
    n_choices = spec.get("num_choices", 4)
    pts = spec.get("points_per_question", 1)

    written = parse_written_answers(words_for(state, sub, body=True), key, n_choices)
    mode = "written" if len(written) >= len(key) / 2 else "bubbles"
    emit({"type": "log", "message": f"{sid}: multiple choice read as {mode} ({len(written)}/{len(key)} written pairs found)"})

    # rows: (question, marked, page, marked_bbox, expected_bbox, fill_ratio)
    rows: list[tuple[str, str | None, int, BBox | None, BBox | None, float]] = []
    if mode == "written":
        for q in sorted(key, key=int):
            if q in written:
                letter, ws = written[q]
                # mark the answer letter itself (the last token), not "number + letter"
                rows.append((q, letter, ws[0]["page"], ws[-1]["bbox"], None, 1.0))
            else:
                rows.append((q, None, sub["pages"][0], None, None, 0.0))
    else:
        rows = list(_grade_bubbles(state, sub, key, n_choices))

    items: list[MCQItem] = []
    annotations: list[Annotation] = []
    for q, marked, page, mbox, ebox, fill in rows:
        expected = key[q]
        correct = marked == expected
        items.append({"question": q, "marked": marked, "expected": expected, "correct": correct, "fill_ratio": fill})
        if mbox:
            annotations.append(
                emit_annotation(
                    {
                        "id": ann_id(sid, "mcq", q),
                        "submission_id": sid,
                        "page": page,
                        "kind": "mcq_correct" if correct else "mcq_incorrect",
                        "boxes": [mbox],
                        "label": "✓" if correct else expected,  # wrong → write the right letter beside it
                        "detail": f"Q{q}: answered {marked}, correct answer {expected}",
                    }
                )
            )
        if not correct and ebox:  # bubble sheets: also circle the bubble they should have filled
            annotations.append(
                emit_annotation(
                    {
                        "id": ann_id(sid, "mcq-exp", q),
                        "submission_id": sid,
                        "page": page,
                        "kind": "mcq_answer",
                        "boxes": [ebox],
                        "label": expected,
                        "detail": f"Q{q}: correct answer {expected}" + ("" if marked else " (left blank)"),
                    }
                )
            )

    missing = [i["question"] for i in items if i["marked"] is None]
    if missing:
        emit({"type": "log", "level": "warn", "message": f"{sid}: no answer found for Q{', Q'.join(missing)}"})

    score = sum(pts for i in items if i["correct"])
    patch = {"mcq": items, "score": float(score), "max_score": float(pts * len(key))}
    emit({"type": "submission", "submission": {"submission_id": sid, **patch}})
    return {"submissions": {sid: patch}, "annotations": annotations}
