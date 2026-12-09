"""Parse a state Department of Education standards PDF into a Parquet lookup table.

Built for Florida's layout (Social Studies 2025; the same code shape is used by
B.E.S.T. ELA/Math), and generic enough for most "SUBJ.grade.strand.n.n" schemes:

    Economics                                   ← section heading = strand name
    SS.8.E.2 Understand the fundamental ...     ← STANDARD  (3-part code + text on the line)
    SS.8.E.2.2                                  ← BENCHMARK (4-part code, text on next lines)
    Explain the economic impact of government policies.
    Benchmark Clarifications:                   ← optional
    Clarification 1: Students will ...

Code anatomy (SS.8.E.2.2): subject SS · grade 8 · strand E · standard 2 · benchmark 2.
Grade tokens: K, 1-8, 68 (= 6-8), 912 (= 9-12).

One row per benchmark (the retrievable unit), carrying its parent standard's text.
Standards that have no benchmarks get a row of their own (benchmark_num = null).

    python -m app.standards_pdf ../FL.SS.Standards.pdf            # writes data/standards/<stem>.parquet
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CODE_RE = re.compile(r"^(?P<code>(?P<subj>[A-Z]{2,5})\.(?P<grade>K|\d{1,3})\.(?P<strand>[A-Z]{1,4})\.(?P<std>\d{1,2})(?:\.(?P<bm>\d{1,3}))?)\b\s*(?P<rest>.*)$")
CLAR_START = re.compile(r"^(Benchmark Clarifications?|Clarifications?)\s*:", re.I)
PAGE_NUM = re.compile(r"^\d{1,4}$")
GRADE_HEAD = re.compile(r"^(Kindergarten|Grades?\s+[K\d][\dK\-]*|Social Studies(\s+Grades?)?\s+[K\d][\dK\-]*)(\s+Grades?\s+[K\d][\dK\-]*)?$", re.I)
SUBJECTS = {"SS": "Social Studies", "ELA": "English Language Arts", "MA": "Mathematics", "SC": "Science"}
GRADE_LABELS = {"68": "6-8", "912": "9-12", "K12": "K-12"}

COLUMNS = [
    "code", "subject_code", "subject", "grade_code", "grade", "strand_code", "strand",
    "standard_code", "standard_num", "standard_text", "benchmark_num", "benchmark_text",
    "clarifications", "page",
]


def _lines(pdf_path: Path) -> list[tuple[str, int]]:
    """All text lines with their page number, minus running headers and page numbers."""
    import pymupdf

    out: list[tuple[str, int]] = []
    with pymupdf.open(pdf_path) as doc:
        # A running header = a line that appears on most pages.
        first_lines: dict[str, int] = {}
        for page in doc:
            for ln in page.get_text().splitlines()[:3]:
                first_lines[ln.strip()] = first_lines.get(ln.strip(), 0) + 1
        headers = {ln for ln, n in first_lines.items() if ln and n > doc.page_count * 0.5}

        for p, page in enumerate(doc, start=1):
            lines = [ln.replace(" ", " ").strip() for ln in page.get_text().splitlines()]
            lines = [ln for ln in lines if ln not in headers and not PAGE_NUM.match(ln)]
            while lines and not lines[0]:      # strip page-edge blanks so text flows across pages
                lines.pop(0)
            while lines and not lines[-1]:
                lines.pop()
            out += [(ln, p) for ln in lines]
    return out


def _is_heading(ln: str) -> bool:
    """Short Title Case line with no terminal punctuation, e.g. 'Civics and Government', 'Grade 1'."""
    if GRADE_HEAD.match(ln):
        return True
    if len(ln) > 45 or ln.endswith((".", ":", ",", ";")) or re.search(r"\.{4,}|\d", ln):
        return False
    words = ln.split()
    return 0 < len(words) <= 6 and all(w[0].isupper() or w.lower() in {"and", "of", "the", "for", "in"} for w in words)


def _clean(parts: list[str]) -> str:
    s = " ".join(x for x in parts if x)
    s = s.replace("�", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def parse_standards_pdf(pdf_path: str | Path) -> list[dict]:
    lines = _lines(Path(pdf_path))
    known_headings: set[str] = set()
    heading = ""
    heading_votes: dict[tuple[str, str], dict[str, int]] = {}   # (subject, strand_code) → {heading: count}
    standards: dict[str, dict] = {}
    benchmarks: dict[str, dict] = {}

    cur: dict | None = None       # record currently collecting text
    field = ""                    # "text" | "clar"

    def close() -> None:
        nonlocal cur
        cur = None

    for i, (ln, page) in enumerate(lines):
        m = CODE_RE.match(ln)
        if m:
            close()
            g = m.groupdict()
            key = (g["subj"], g["strand"])
            if heading:
                votes = heading_votes.setdefault(key, {})
                votes[heading] = votes.get(heading, 0) + 1
            if g["bm"] is None:                        # STANDARD line
                rec = standards.setdefault(g["code"], {"code": g["code"], "text": [], "page": page, **g})
                if not rec["text"]:
                    rec["text"] = [g["rest"]]
                    cur, field = rec, "text"
            else:                                      # BENCHMARK
                if g["code"] in benchmarks and benchmarks[g["code"]]["text"]:
                    continue                           # repeated in a course listing — keep the first full one
                rec = {"code": g["code"], "text": [g["rest"]] if g["rest"] else [], "clar": [], "page": page, **g}
                benchmarks[g["code"]] = rec
                cur, field = rec, "text"
            continue

        if not ln:
            # blank line ends the main text; clarifications continue while the next line is a clarification
            if cur is not None and field == "clar":
                nxt = next((l for l, _ in lines[i + 1 : i + 4] if l), "")
                if not nxt.lower().startswith("clarification"):
                    close()
            elif cur is not None and any(cur["text"]):
                close()
            continue

        if cur is not None and CLAR_START.match(ln) and "clar" in cur:
            field = "clar"
            rest = CLAR_START.sub("", ln).strip()
            if rest:
                cur["clar"].append(rest)
            continue

        if cur is not None:
            # A heading can follow a record's last sentence with no blank line in between.
            bucket = cur["clar" if field == "clar" else "text"]
            if bucket and bucket[-1].rstrip().endswith((".", ")", "?")) and _is_heading(ln):
                close()
            else:
                bucket.append(ln)
                continue

        # Not inside a record: short title-case lines are section headings (strand names).
        if _is_heading(ln):
            heading = ln
            known_headings.add(ln)

    strand_names = {k: max(v, key=v.get) for k, v in heading_votes.items()}
    _repair_typo_codes(standards, benchmarks)

    rows: list[dict] = []
    for code, b in benchmarks.items():
        std = standards.get(f'{b["subj"]}.{b["grade"]}.{b["strand"]}.{b["std"]}', {})
        rows.append(_row(b, std, strand_names, benchmark=True))
    has_bm = {f'{b["subj"]}.{b["grade"]}.{b["strand"]}.{b["std"]}' for b in benchmarks.values()}
    for code, s in standards.items():
        if code not in has_bm:
            rows.append(_row(s, s, strand_names, benchmark=False))
    rows.sort(key=lambda r: r["page"])
    return [r for r in rows if r["benchmark_text"] or r["standard_text"]]


def _repair_typo_codes(standards: dict[str, dict], benchmarks: dict[str, dict]) -> None:
    """Source typos like 'SS.91.FL.4' (should be SS.912.FL.4): a standard with no benchmarks of its own
    whose grade token is a prefix of the grade its benchmarks actually use gets re-keyed."""
    parents = {f'{b["subj"]}.{b["grade"]}.{b["strand"]}.{b["std"]}': b for b in benchmarks.values()}
    for code in list(standards):
        if code in parents:
            continue
        s = standards[code]
        for pcode, b in parents.items():
            if (b["subj"], b["strand"], b["std"]) == (s["subj"], s["strand"], s["std"]) and b["grade"].startswith(s["grade"])                     and pcode not in standards:
                standards[pcode] = {**s, "code": pcode, "grade": b["grade"]}
                del standards[code]
                break


def _row(rec: dict, std: dict, strand_names: dict, benchmark: bool) -> dict:
    subj, grade, strand = rec["subj"], rec["grade"], rec["strand"]
    return {
        "code": rec["code"],
        "subject_code": subj,
        "subject": SUBJECTS.get(subj, subj),
        "grade_code": grade,
        "grade": GRADE_LABELS.get(grade, grade),
        "strand_code": strand,
        "strand": strand_names.get((subj, strand), strand),
        "standard_code": f"{subj}.{grade}.{strand}.{rec['std']}",
        "standard_num": int(rec["std"]),
        "standard_text": _clean(std.get("text", [])),
        "benchmark_num": int(rec["bm"]) if benchmark else None,
        "benchmark_text": _clean(rec["text"]) if benchmark else "",
        "clarifications": _clean(rec.get("clar", [])),
        "page": rec["page"],
    }


def build_table(pdf_path: str | Path, out_path: str | Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = parse_standards_pdf(pdf_path)
    schema = pa.schema(
        [(c, pa.int32() if c in ("standard_num", "benchmark_num", "page") else pa.string()) for c in COLUMNS]
    )
    table = pa.Table.from_pylist(rows, schema=schema).replace_schema_metadata({"source_pdf": Path(pdf_path).name})
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return out


def is_standards_pdf(pdf_path: str | Path, sample_pages: int = 40, min_codes: int = 15) -> bool:
    """Cheap sniff: does the PDF contain many line-leading standard codes?"""
    import pymupdf

    n = 0
    with pymupdf.open(pdf_path) as doc:
        step = max(1, doc.page_count // sample_pages)
        for p in range(0, doc.page_count, step):
            n += sum(1 for ln in doc[p].get_text().splitlines() if CODE_RE.match(ln.strip()))
            if n >= min_codes:
                return True
    return False


if __name__ == "__main__":
    from app.config import settings

    src = Path(sys.argv[1])
    out = build_table(src, settings.data_dir / "standards" / f"{src.stem}.parquet")
    print(f"wrote {out}")
