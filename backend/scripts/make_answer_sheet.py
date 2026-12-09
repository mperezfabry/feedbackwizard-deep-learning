"""Generate a printable bubble answer sheet in the exact layout grade_multiple_choice expects.

    python scripts/make_answer_sheet.py "System Quiz" --questions 15 --choices 4 -o quiz_sheet.pdf
    python scripts/make_answer_sheet.py "System Quiz" --key "../System Quiz Answer Key.csv" --copies 30

Layout rules the detector relies on: one column of questions, one row of N
bubbles per question, nothing else round and bubble-sized on the page, and the
"Name:" line in the top quarter (that's how split_and_identify finds a new paper).
`--fill-from` is for testing only: it pre-fills bubbles from a CSV of answers.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pymupdf

LETTERS = "ABCDEFGH"
PAGE_W, PAGE_H = 612, 792            # US Letter, points
TOP, ROW_H, X0, COL_W, R = 170, 24, 140, 40, 7.5
MAX_Q = int((PAGE_H - TOP - 50) // ROW_H)


def draw_answer_sheet(
    page: pymupdf.Page,
    title: str,
    n_questions: int,
    n_choices: int = 4,
    name: str | None = None,
    period: str | None = None,
    answers: dict[int, str] | None = None,
) -> None:
    if n_questions > MAX_Q:
        raise ValueError(f"At most {MAX_Q} questions fit in one column")
    page.insert_text((72, 60), title, fontsize=18, fontname="helv")
    page.insert_text(
        (72, 100),
        f"Name: {name or '______________________________'}    Period: {period or '_____'}",
        fontsize=13,
        fontname="helv",
    )
    page.insert_text((72, 128), "Fill in one bubble completely for each question.", fontsize=10, fontname="helv")
    for j in range(n_choices):
        page.insert_text((X0 + j * COL_W - 4, TOP - 18), LETTERS[j], fontsize=11, fontname="helv")
    for q in range(1, n_questions + 1):
        cy = TOP + (q - 1) * ROW_H
        page.insert_text((X0 - 50, cy + 4), f"{q}.", fontsize=11, fontname="helv")
        for j in range(n_choices):
            center = (X0 + j * COL_W, cy)
            filled = answers and answers.get(q) == LETTERS[j]
            page.draw_circle(center, R, color=(0, 0, 0), fill=(0, 0, 0) if filled else None, width=1.2)


def read_key(path: Path) -> dict[int, str]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return {int("".join(ch for ch in r[0] if ch.isdigit())): r[1].strip().upper() for r in rows[1:] if len(r) >= 2 and r[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("title")
    ap.add_argument("--questions", type=int)
    ap.add_argument("--choices", type=int, default=4)
    ap.add_argument("--key", type=Path, help="answer-key CSV; sets --questions and --choices")
    ap.add_argument("--fill-from", type=Path, help="TESTING: CSV of answers to pre-fill")
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("-o", "--out", type=Path, default=Path("answer_sheet.pdf"))
    a = ap.parse_args()

    n, k = a.questions, a.choices
    if a.key:
        key = read_key(a.key)
        n = max(key)
        k = max(k, max(LETTERS.index(v) + 1 for v in key.values()))
    if not n:
        ap.error("--questions or --key required")
    fill = read_key(a.fill_from) if a.fill_from else None

    doc = pymupdf.open()
    for _ in range(a.copies):
        draw_answer_sheet(doc.new_page(width=PAGE_W, height=PAGE_H), a.title, n, k, answers=fill)
    doc.save(a.out)
    print(f"wrote {a.out} ({a.copies} page(s), {n} questions × {k} choices)")


if __name__ == "__main__":
    main()
