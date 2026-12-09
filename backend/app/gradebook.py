"""The built-in gradebook: students, assignments and scores, stored as course/gradebook.json.

It is the source of truth for the roster and the assignment list:
  * Seeded from any gradebook spreadsheet in the course folder (.csv / .xlsx / .ods). Each new or
    re-uploaded spreadsheet is MERGED in: new students and assignment columns are added, numeric
    cells become "import" scores. Nothing in the app's gradebook is ever deleted by an import.
  * The teacher adds / edits / deletes assignments and students and edits scores on /gradebook.
  * "None, add a new one" while grading creates an assignment here mid-run.
  * Finished papers write their score in (source "auto"), scaled to the assignment's points if set.
    A score the teacher typed (source "teacher") is never overwritten by grading or imports.

Assignment record:
  {"id", "title", "kind": "auto"|"essay"|"mcq", "points": float|None,
   "rubric": <rubric file stem>|None,     None = match a rubric file by name (as before)
   "answer_key": {"1": "A", ...}|None,    typed in the app; else an answer-key file matched by name
   "prompt": str|None, "source": "import"|"teacher"|"scan", "created": ts}
kind "auto" = MCQ if an answer key is found, else essay (rubric if one matches, else state standards).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from app.config import settings

FILE = "gradebook.json"
_lock = threading.RLock()


def _dir(d: str | Path | None) -> Path:
    return Path(d) if d else settings.course_dir


def path(d: str | Path | None = None) -> Path:
    return _dir(d) / FILE


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load(d: str | Path | None = None) -> dict | None:
    p = path(d)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _save(book: dict, d: str | Path | None) -> None:
    p = path(d)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _empty() -> dict:
    return {"version": 1, "students": [], "assignments": [], "grades": {}, "imports": {}}


def _edit(d, fn):
    """Read-modify-write under a lock; returns fn's result."""
    with _lock:
        book = load(d) or _empty()
        out = fn(book)
        _save(book, d)
        return out


# --------------------------------------------------------------------------- #
# imports from spreadsheets (called by app/course.py when it finds a gradebook file)
# --------------------------------------------------------------------------- #
def split_title(header: str) -> tuple[str, float | None]:
    """'Essay 1 (20)' → ('Essay 1', 20.0) — our CSV export writes points that way."""
    m = re.fullmatch(r"(.*\S)\s*\((\d+(?:\.\d+)?)\s*(?:pts?|points)?\)", header.strip(), re.I)
    return (m.group(1), float(m.group(2))) if m else (header.strip(), None)


def merge_import(d, rel: str, mtime: float, roster: list[dict], titles: list[str], cells: list[tuple]) -> bool:
    """Merge one spreadsheet into the app gradebook, once per (file, mtime). Returns True if it changed."""
    with _lock:
        book = load(d) or _empty()
        if book["imports"].get(rel) == mtime:
            return False
        have_s = {s["id"] for s in book["students"]}
        for s in roster:
            if s["id"] not in have_s:
                book["students"].append({"id": s["id"], "name": s["name"], "period": s["period"]})
                have_s.add(s["id"])
        have_a = {a["id"] for a in book["assignments"]}
        for t in titles:
            title, points = split_title(t)
            if slug(title) and slug(title) not in have_a:
                a = _new_assignment(title, source="import")
                a["points"] = points
                book["assignments"].append(a)
                have_a.add(slug(title))
        for sid, title, value in cells:
            try:
                score = float(str(value).replace("%", ""))
            except ValueError:
                continue
            aid = slug(split_title(title)[0])
            row = book["grades"].setdefault(sid, {})
            old = row.get(aid)
            if old is None or old.get("source") == "import":
                row[aid] = {"score": score, "source": "import"}
        book["imports"][rel] = mtime
        _save(book, d)
        return True


# --------------------------------------------------------------------------- #
# assignments / students / grades
# --------------------------------------------------------------------------- #
def parse_answer_key(text: str | dict | None) -> dict | None:
    """'1 A, 2 C' / '1. A\\n2) C' / 'ACBD' → {"1": "A", "2": "C", ...}."""
    if not text:
        return None
    if isinstance(text, dict):
        return {str(k): str(v).strip().upper()[:1] for k, v in text.items() if str(v).strip()} or None
    pairs = re.findall(r"(\d+)\s*[.):\-=]?\s*([A-Ha-h])\b", text)
    if pairs:
        return {q: a.upper() for q, a in pairs}
    letters = re.sub(r"[^A-Ha-h]", "", text)
    return {str(i + 1): c.upper() for i, c in enumerate(letters)} or None


def _new_assignment(title: str, *, kind="auto", points=None, rubric=None, answer_key=None, prompt=None,
                    source="teacher") -> dict:
    return {"id": slug(title), "title": title.strip(), "kind": kind, "points": points, "rubric": rubric or None,
            "answer_key": parse_answer_key(answer_key), "prompt": (prompt or "").strip() or None,
            "source": source, "created": time.time()}


def _clean_fields(fields: dict) -> dict:
    out = {}
    if "title" in fields and str(fields["title"]).strip():
        out["title"] = str(fields["title"]).strip()
    if "kind" in fields:
        if fields["kind"] not in ("auto", "essay", "mcq"):
            raise ValueError("kind must be auto, essay or mcq")
        out["kind"] = fields["kind"]
    if "points" in fields:
        p = fields["points"]
        out["points"] = float(p) if p not in (None, "") else None
        if out["points"] is not None and out["points"] <= 0:
            raise ValueError("points must be positive")
    if "rubric" in fields:
        out["rubric"] = fields["rubric"] or None
    if "answer_key" in fields:
        out["answer_key"] = parse_answer_key(fields["answer_key"])
    if "prompt" in fields:
        out["prompt"] = (fields["prompt"] or "").strip() or None
    return out


def check_new(title: str | None, fields: dict) -> dict:
    """Validate a new-assignment form; raises ValueError with a message for the teacher."""
    if not slug((title or "").strip()):
        raise ValueError("title is required")
    clean = _clean_fields(fields)
    if clean.get("kind") == "mcq" and not clean.get("answer_key"):
        raise ValueError("a multiple-choice assignment needs an answer key (e.g. 1 A, 2 C, 3 B)")
    return clean


def add_assignment(d=None, *, title: str, source: str = "teacher", **fields) -> dict:
    """Create an assignment (or return the existing one with the same title)."""
    clean = check_new(title, fields)
    title = title.strip()

    def fn(book):
        for a in book["assignments"]:
            if a["id"] == slug(title):
                return a
        a = _new_assignment(title, source=source)
        a.update(clean)
        book["assignments"].append(a)
        return a
    return _edit(d, fn)


def update_assignment(d, aid: str, fields: dict) -> dict:
    clean = _clean_fields(fields)

    def fn(book):
        a = next((a for a in book["assignments"] if a["id"] == aid), None)
        if a is None:
            raise KeyError(aid)
        a.update(clean)            # id stays fixed even if the title changes, so scores stay attached
        if a.get("kind") == "mcq" and not a.get("answer_key"):
            raise ValueError("a multiple-choice assignment needs an answer key")
        return a
    return _edit(d, fn)


def delete_assignment(d, aid: str) -> None:
    def fn(book):
        book["assignments"] = [a for a in book["assignments"] if a["id"] != aid]
        for row in book["grades"].values():
            row.pop(aid, None)
    _edit(d, fn)


def add_student(d=None, *, name: str, period: str = "", sid: str | None = None,
                job: str | None = None, exist_ok: bool = False) -> dict:
    """`job` marks a student added mid-run (see split_and_identify); `exist_ok` returns the existing
    record instead of failing (a resumed run replays the teacher's answers)."""
    name = (name or "").strip()
    if not name:
        raise ValueError("name is required")

    def fn(book):
        new_id = (sid or "").strip() or f"{slug(period) or 'class'}-{slug(name)}"
        old = next((s for s in book["students"] if s["id"] == new_id), None)
        if old:
            if exist_ok:
                return old
            raise ValueError(f"a student with id {new_id} already exists")
        s = {"id": new_id, "name": name, "period": (period or "").strip()}
        if job:
            s["job"] = job
        book["students"].append(s)
        return s
    return _edit(d, fn)


def delete_student(d, sid: str) -> None:
    def fn(book):
        book["students"] = [s for s in book["students"] if s["id"] != sid]
        book["grades"].pop(sid, None)
    _edit(d, fn)


def set_grade(d, sid: str, aid: str, score: float | None, *, source: str = "teacher", **extra) -> bool:
    """Write one score. Grading ("auto") never overwrites a score the teacher typed. Returns True if written."""
    def fn(book):
        row = book["grades"].setdefault(sid, {})
        if score is None:
            row.pop(aid, None)
            return True
        old = row.get(aid)
        if source == "auto" and old and old.get("source") == "teacher":
            return False
        row[aid] = {"score": round(float(score), 2), "source": source, "at": time.time(), **extra}
        return True
    return _edit(d, fn)


def record_result(d, row: dict, job_id: str) -> bool:
    """A graded paper → its score in the gradebook, scaled to the assignment's points if set."""
    book = load(d)
    if not book or not row.get("student_id"):
        return False
    if not any(s["id"] == row["student_id"] for s in book["students"]):
        return False
    a = next((a for a in book["assignments"] if a["id"] == row["assignment_id"]), None)
    if a is None:
        return False
    score, mx = float(row["score"]), float(row["max_score"] or 0)
    if a.get("points") and mx:
        score = score / mx * a["points"]
    return set_grade(d, row["student_id"], a["id"], score, source="auto", job=job_id,
                     raw=f"{row['score']}/{row['max_score']}")


def to_csv(d=None) -> str:
    """Period, Student ID, Student, one column per assignment (header shows the points)."""
    import csv
    import io

    book = load(d) or _empty()
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = book["assignments"]
    w.writerow(["Period", "Student ID", "Student"]
               + [f"{a['title']} ({a['points']:g})" if a.get("points") else a["title"] for a in cols])
    for s in sorted(book["students"], key=lambda s: (s["period"], s["name"])):
        g = book["grades"].get(s["id"], {})
        w.writerow([s["period"], s["id"], s["name"]] + [g[a["id"]]["score"] if a["id"] in g else "" for a in cols])
    return buf.getvalue()
