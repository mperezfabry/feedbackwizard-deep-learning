"""Load the teacher's course folder: gradebook + answer keys + rubrics (+ optional standards).

Files are recognized by CONTENT, not by exact name, and matched to gradebook assignments by
fuzzy-matching the file name against the assignment column headers. Spreadsheets can be
.xlsx, .ods (LibreOffice) or .csv, and may sit in the folder or one subfolder down
(e.g. gradebook/Gradebook2026.ods, rubrics/Multiple Choice Assessment.ods).

  gradebook           IMPORTED into the app's built-in gradebook (course/gradebook.json, see
                      app/gradebook.py), which is then the source of the roster + assignments.
                      One tab per class period. A header row with a "Student"/"Name" column
                      (or "First"/"Last"); optional "ID" column; every other header (except
                      Period/Email/Total/Average/Grade…) is an assignment.
  answer key          2 columns  "Question" (or "Question #"), "Answer"      → MCQ
  rubric              6 columns  "Criteria", "Percentage of Total", "1", "2", "3", "4" → essay
  <anything>.txt      optional prompt / blank-copy text for an assignment (improves
                      the classifier and the thesis check)
  standards table     optional "id","text" columns — your state standards (RAG)
  <state>.pdf         a DoE standards PDF (e.g. FL.SS.Standards.pdf) — parsed once into
                      data/standards/<stem>.parquet (see app/standards_pdf.py)

An assignment with neither an answer key nor a rubric is an essay graded against
the closest state standard. If no gradebook is found, the bundled example JSON files
in backend/data are used so the pipeline still runs.

Normalized output shape (used by every node):
  students:    [{"id", "name", "period"}]
  assignments: [{"id", "title", "type": "mcq"|"essay", "answer_key"?, "num_choices"?,
                 "points_per_question"?, "rubric"?, "prompt"?, "exemplars"}]
  standards:   [{"id", "text", "embed_text", "grade", "strand", "standard_code", "standard_text",
                 "benchmark_text", "clarifications", "page"}]   (only id/text guaranteed)
"""

from __future__ import annotations

import csv
import functools
import json
import re
from pathlib import Path

from thefuzz import fuzz, process

from app import gradebook
from app.config import settings

SKIP_HEADERS = re.compile(r"^(period|class|section|email|e-mail|total|average|avg|grade|final|%|percent|notes?|comments?)\b", re.I)
LETTERS = "ABCDEFGH"


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def course_dir() -> Path:
    return settings.course_dir


def load(directory: str | None = None) -> dict:
    d = Path(directory) if directory else course_dir()
    return _load_cached(str(d), _fingerprint(d))


def students(directory: str | None = None) -> list[dict]:
    return load(directory)["students"]


def assignments(directory: str | None = None) -> list[dict]:
    return load(directory)["assignments"]


def assignment(assignment_id: str, directory: str | None = None) -> dict:
    for a in assignments(directory):
        if a["id"] == assignment_id:
            return a
    raise KeyError(assignment_id)


def standards(directory: str | None = None, filtered: bool = True) -> list[dict]:
    """All standards, optionally narrowed by STANDARDS_GRADES / STANDARDS_STRANDS (comma lists)."""
    rows = load(directory)["standards"]
    if not filtered:
        return rows
    grades = {g.strip().lower() for g in settings.standards_grades.split(",") if g.strip()}
    strands = {s.strip().lower() for s in settings.standards_strands.split(",") if s.strip()}
    out = [
        r for r in rows
        if (not grades or str(r.get("grade", "")).lower() in grades)
        and (not strands or str(r.get("strand", "")).lower() in strands or str(r.get("strand_code", "")).lower() in strands)
    ]
    return out or rows


def standard(code: str, directory: str | None = None) -> dict | None:
    """Exact lookup by code, e.g. standard("SS.8.E.2.2")."""
    return next((r for r in load(directory)["standards"] if r["id"].upper() == code.upper()), None)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
TABLE_EXT = {".xlsx", ".ods", ".csv"}
SKIP_DIRS = {"backend", "frontend", "node_modules", "scans", "jobs", "standards", "handwriting"}


def _files(d: Path, exts: set[str]) -> list[Path]:
    """Matching files in `d` and one subfolder level down (skipping code folders and lock files)."""
    if not d.is_dir():
        return []
    cands = list(d.iterdir())
    for sub in list(cands):
        if sub.is_dir() and not sub.name.startswith(".") and sub.name not in SKIP_DIRS:
            cands += list(sub.iterdir())
    return sorted(
        p for p in cands
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(("~$", ".~lock", "."))
    )


def _fingerprint(d: Path) -> tuple:
    """Changes whenever a relevant file is added/edited, so edits are picked up without a restart."""
    files = _files(d, TABLE_EXT | {".txt", ".pdf"})
    gb = gradebook.path(d)
    if gb.exists():
        files.append(gb)
    return tuple(sorted((str(p), p.stat().st_mtime_ns) for p in files))


def describe(directory: str | None = None) -> dict:
    """What each course file was recognized as (for the course page)."""
    d = Path(directory) if directory else course_dir()
    data = load(str(d))
    return {"files": data.get("files", []), "students": data["students"],
            "assignments": [{k: a.get(k) for k in ("id", "title", "type", "answer_key", "rubric")} for a in data["assignments"]],
            "standards": {"count": len(data["standards"]),
                          "source": sorted({r.get("source", "example") for r in data["standards"]})},
            "gradebook": data.get("source"), "rubric_files": data.get("rubric_files", [])}


def rubric_files(directory: str | None = None) -> list[str]:
    return load(directory).get("rubric_files", [])


@functools.lru_cache(maxsize=4)
def _load_cached(directory: str, _fp: tuple) -> dict:
    d = Path(directory)
    keys, rubrics, std_tables, books = {}, {}, [], []
    files: list[dict] = []
    for p in _files(d, TABLE_EXT):
        try:
            tables = _read_tables(p)
        except Exception as e:  # a corrupt/locked file shouldn't take the whole course down
            files.append({"path": p.relative_to(d).as_posix(), "kind": "error", "detail": str(e)})
            continue
        kind, data = _sniff_rows(tables[0][1]) if tables else ("unknown", None)
        if kind == "answer_key":
            keys[p.stem] = data
        elif kind == "rubric":
            rubrics[p.stem] = data
        elif kind == "standards":
            std_tables.append(data)
        elif any(_header_row(rows) is not None for _, rows in tables):
            kind = "gradebook"
            books.append((p.stat().st_mtime, p, tables))
        files.append({"path": p.relative_to(d).as_posix(), "kind": kind})
    prompts = {p.stem: p.read_text(encoding="utf-8", errors="ignore") for p in _files(d, {".txt"})}

    # Every gradebook spreadsheet is merged (once per version) into the app's gradebook.
    for mtime, p, tables in sorted(books, key=lambda x: x[0]):
        roster, titles, cells = _read_gradebook(tables)
        gradebook.merge_import(d, p.relative_to(d).as_posix(), mtime, roster, titles, cells)
    book = gradebook.load(d)

    if not book:
        data = _load_example_json()
        pdf_stds = _standards_from_pdfs(d)
        if pdf_stds:
            data["standards"] = pdf_stds
        data["files"] = files
        data["rubric_files"] = sorted(rubrics)
        return data

    assignments_out = [_build_assignment(rec, keys, rubrics, prompts) for rec in book["assignments"]]
    stds = std_tables[0] if std_tables else (_standards_from_pdfs(d) or _example_standards())
    sources = sorted(book.get("imports", {}))
    return {"students": book["students"], "assignments": assignments_out, "standards": stds,
            "source": "built-in" + (f" (imported {', '.join(sources)})" if sources else ""),
            "files": files, "rubric_files": sorted(rubrics)}


def _build_assignment(rec: dict, keys: dict, rubrics: dict, prompts: dict) -> dict:
    """App gradebook record + course files → the grading spec every node uses."""
    title, kind = rec["title"], rec.get("kind", "auto")
    a: dict = {"id": rec["id"], "title": title, "exemplars": [title], "points": rec.get("points")}
    key = rec.get("answer_key") or (None if kind == "essay" else _match(title, keys))
    rubric = rubrics.get(rec["rubric"]) if rec.get("rubric") else (None if kind == "mcq" else _match(title, rubrics))
    prompt = rec.get("prompt") or _match(title, prompts)
    if prompt:
        a["prompt"] = prompt.strip()
        a["exemplars"].append(prompt)
    if key and kind != "essay":
        n_choices = max(4, max((LETTERS.index(v) + 1 for v in key.values() if v in LETTERS), default=4))
        a.update(type="mcq", answer_key=key, num_choices=n_choices, points_per_question=1)
        # Handwritten answer lists OCR as "1. A 2. C ..."; bubble sheets as "1 A B C D ...".
        a["exemplars"].append(f"{title} Name Period " + " ".join(f"{q}. {v}" for q, v in key.items()))
        a["exemplars"].append(
            f"{title} Name Period Answer Sheet fill in the bubble completely "
            + " ".join(f"{q} " + " ".join(LETTERS[:n_choices]) for q in key)
        )
    else:
        a.update(type="essay", rubric=rubric)
        if rubric:
            a["exemplars"].append(
                title + " " + " ".join(c["name"] + " " + " ".join(c["levels"].values()) for c in rubric["criteria"])
            )
    return a


def _match(title: str, files: dict[str, object]):
    """Fuzzy-match a gradebook column title to a file stem (e.g. 'Essay Rubric' ↔ 'Short Essay')."""
    if not files:
        return None
    clean = {stem: re.sub(r"[_\-]+|\b(answer|key|rubric|lookup|table|prompt)\b", " ", stem, flags=re.I) for stem in files}
    best = process.extractOne(title, clean, scorer=fuzz.token_set_ratio)
    return files[best[2]] if best and best[1] >= 70 else None


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# --------------------------------------------------------------------------- #
# spreadsheets (.xlsx / .ods / .csv) → [(sheet name, rows of strings)]
# --------------------------------------------------------------------------- #
def _read_tables(path: Path) -> list[tuple[str, list[list[str]]]]:
    ext = path.suffix.lower()
    if ext == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            tables = [(path.stem, [list(r) for r in csv.reader(f)])]
    elif ext == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        tables = [(ws.title, [["" if c is None else str(c) for c in r] for r in ws.iter_rows(values_only=True)])
                  for ws in wb.worksheets]
        wb.close()
    elif ext == ".ods":
        tables = _read_ods(path)
    else:
        return []
    out = []
    for name, rows in tables:
        rows = [[_num(c.strip()) for c in r] for r in rows]
        rows = [r for r in rows if any(r)]
        for r in rows:
            while r and not r[-1]:
                r.pop()
        out.append((name, rows))
    return out


def _num(s: str) -> str:
    """'25.0' → '25' (spreadsheets store whole numbers as floats)."""
    return s[:-2] if re.fullmatch(r"-?\d+\.0", s) else s


def _read_ods(path: Path) -> list[tuple[str, list[list[str]]]]:
    """Minimal OpenDocument spreadsheet reader (no extra dependency)."""
    import xml.etree.ElementTree as ET
    import zipfile

    T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    X = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    O = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    out = []
    for tbl in root.iter(T + "table"):
        rows: list[list[str]] = []
        for row in tbl.iter(T + "table-row"):
            cells: list[str] = []
            for c in row:
                if c.tag not in (T + "table-cell", T + "covered-table-cell"):
                    continue
                rep = int(c.get(T + "number-columns-repeated", "1"))
                txt = "\n".join("".join(p.itertext()) for p in c.findall(X + "p")) or c.get(O + "value", "")
                cells += [txt] * min(rep, 64)
            while cells and not cells[-1].strip():
                cells.pop()
            if cells:
                rows += [cells] * min(int(row.get(T + "number-rows-repeated", "1")), 1000)
        out.append((tbl.get(T + "name", path.stem), rows))
    return out


# --------------------------------------------------------------------------- #
# gradebook
# --------------------------------------------------------------------------- #
NAME_HDR = re.compile(r"name|first|last|^students?$", re.I)


def _header_row(rows: list[list[str]]) -> int | None:
    return next((i for i, r in enumerate(rows[:15]) if any(NAME_HDR.search(c) for c in r)), None)


def _read_gradebook(tables: list[tuple[str, list[list[str]]]]) -> tuple[list[dict], list[str], list[tuple]]:
    """→ roster, assignment column titles, and filled cells [(student_id, title, value)]."""
    roster: list[dict] = []
    titles: list[str] = []
    cells: list[tuple] = []
    for sheet, rows in tables:
        hdr_i = _header_row(rows)
        if hdr_i is None:
            continue
        hdr = rows[hdr_i]
        low = [h.lower() for h in hdr]
        name_c = next((i for i, h in enumerate(low) if ("name" in h or re.fullmatch(r"students?", h))
                       and "first" not in h and "last" not in h), None)
        first_c = next((i for i, h in enumerate(low) if "first" in h), None)
        last_c = next((i for i, h in enumerate(low) if "last" in h), None)
        id_c = next((i for i, h in enumerate(low) if re.fullmatch(r"(student\s*)?(id|#|number|no\.?)", h)), None)
        per_c = next((i for i, h in enumerate(low) if re.fullmatch(r"period|class|section|hour|block", h.strip())), None)
        used = {c for c in (name_c, first_c, last_c, id_c) if c is not None}
        cols = [i for i, h in enumerate(hdr) if h and i not in used and not SKIP_HEADERS.match(h)]
        for i in cols:
            if hdr[i] not in titles:
                titles.append(hdr[i])
        for r in rows[hdr_i + 1 :]:
            r = r + [""] * (len(hdr) - len(r))
            if name_c is not None:
                name = r[name_c]
            else:
                name = " ".join(x for x in (r[first_c] if first_c is not None else "", r[last_c] if last_c is not None else "") if x)
            if not name:
                continue
            period = r[per_c] if per_c is not None and r[per_c] else sheet   # a Period column wins over the tab name
            if per_c is not None and re.fullmatch(r"\d+", period):
                period = f"Period {period}"
            sid = r[id_c] if id_c is not None and r[id_c] else f"{_slug(period)}-{_slug(name)}"
            roster.append({"id": sid, "name": name, "period": period})
            cells += [(sid, hdr[i], r[i]) for i in cols if r[i].strip()]
    return roster, titles, cells


# --------------------------------------------------------------------------- #
# answer keys / rubrics / standards tables
# --------------------------------------------------------------------------- #
def _pct(s: str) -> float:
    v = float(s.replace("%", "").strip() or 0)
    return v * 100 if 0 < v <= 1 and "%" not in s else v


def _sniff_rows(rows: list[list[str]]) -> tuple[str, object]:
    if not rows:
        return "unknown", None
    hdr = [h.lower() for h in rows[0]]

    if any("criteri" in h for h in hdr) and {"1", "2", "3", "4"} <= {h.strip() for h in hdr}:
        ci = next(i for i, h in enumerate(hdr) if "criteri" in h)
        pi = next((i for i, h in enumerate(hdr) if "percent" in h or "%" in h or "weight" in h), None)
        lv = {lvl: hdr.index(lvl) for lvl in ("1", "2", "3", "4")}
        crit = []
        for r in rows[1:]:
            r = r + [""] * (len(hdr) - len(r))
            if not r[ci]:
                continue
            crit.append(
                {
                    "id": _slug(r[ci]),
                    "name": r[ci],
                    "weight_pct": _pct(r[pi]) if pi is not None else 0.0,
                    "levels": {k: r[i] for k, i in lv.items()},
                }
            )
        if crit and not any(c["weight_pct"] for c in crit):  # no weights given → equal
            for c in crit:
                c["weight_pct"] = 100 / len(crit)
        return "rubric", {"criteria": crit}

    if len(hdr) >= 2 and re.search(r"question|^q|#|num", hdr[0]) and "answer" in hdr[1]:
        key = {}
        for r in rows[1:]:
            if len(r) >= 2 and r[0] and r[1]:
                key[re.sub(r"\D", "", r[0]) or r[0]] = r[1].strip().upper()[:1]
        return "answer_key", key

    if "text" in hdr or "description" in hdr or "standard" in " ".join(hdr):
        ii = next((i for i, h in enumerate(hdr) if h in ("id", "code", "benchmark") or "standard" in h), 0)
        ti = next((i for i, h in enumerate(hdr) if h in ("text", "description")), len(hdr) - 1)
        return "standards", [{"id": r[ii], "text": r[ti]} for r in rows[1:] if len(r) > max(ii, ti)]

    return "unknown", None


# --------------------------------------------------------------------------- #
# standards PDFs → Parquet
# --------------------------------------------------------------------------- #
def _standards_from_pdfs(d: Path) -> list[dict]:
    """Parse every standards PDF in the folder (cached as Parquet) and return retrieval rows."""
    import pyarrow.parquet as pq

    from app.standards_pdf import build_table, is_standards_pdf

    out: list[dict] = []
    cache_dir = settings.data_dir / "standards"
    for pdf in _files(d, {".pdf"}):
        pq_path = cache_dir / f"{pdf.stem}.parquet"
        fresh = pq_path.exists() and pq_path.stat().st_mtime >= pdf.stat().st_mtime
        if not fresh:
            if not is_standards_pdf(pdf):
                continue
            build_table(pdf, pq_path)
        for r in pq.read_table(pq_path).to_pylist():
            body = r["benchmark_text"] or r["standard_text"]
            out.append(
                {
                    "id": r["code"],
                    "text": body,
                    # what gets embedded: hierarchy context + benchmark, so "economics policy" finds SS.8.E.2.2
                    "embed_text": f'{r["strand"]}, grade {r["grade"]}. {r["standard_text"]} {r["benchmark_text"]}'.strip(),
                    **{k: r[k] for k in ("subject", "grade", "strand_code", "strand", "standard_code",
                                         "standard_text", "benchmark_text", "clarifications", "page")},
                    "source": pdf.name,
                }
            )
    return out


# --------------------------------------------------------------------------- #
# bundled examples (used until the real course files exist)
# --------------------------------------------------------------------------- #
def _example_standards() -> list[dict]:
    return json.loads(settings.example_standards_path.read_text(encoding="utf-8"))["standards"]


def _load_example_json() -> dict:
    roster = json.loads(settings.example_roster_path.read_text(encoding="utf-8"))
    book = json.loads(settings.example_gradebook_path.read_text(encoding="utf-8"))
    return {
        "students": [{**s, "period": roster.get("class", "")} for s in roster["students"]],
        "assignments": book["assignments"],
        "standards": _example_standards(),
        "source": "examples",
    }
