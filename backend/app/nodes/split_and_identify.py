"""Node 2 — split the scan into per-student submissions and match names to the roster.

Splitting rule (deterministic): a page whose top 25% contains a "Name" label
starts a new submission; following pages without one belong to it.

Name matching: thefuzz `token_sort_ratio` (handles "Smith, Jane" vs "Jane Smith"); a roster of first
names only matches the best single written word ("James Smith" → "James").
If the best score < NAME_MATCH_THRESHOLD the graph pauses with `interrupt()` and
the teacher picks/types the student in the HITL panel, or adds them to the gradebook as a NEW
student ({"new_student": {"name", "period"}}).

NOTE: on resume LangGraph re-runs this node from the top, so everything before
`interrupt()` must be deterministic/idempotent (it is — annotation ids are hashed). For the same
reason, students added during THIS run are left out of this run's fuzzy matching: otherwise, after
a resume, an earlier paper could stop interrupting and the teacher's answers would shift onto the
wrong papers. Adding the same new student again on replay returns the existing record.
"""

from __future__ import annotations

import re

from langgraph.types import interrupt
from thefuzz import fuzz, process

from app import course, gradebook
from app.config import settings
from app.nodes.common import ann_id, emit, emit_annotation, traced, union
from app.state import Annotation, GraderState, Submission, Word

NAME_LABEL = re.compile(r"^name[:\-_]*$", re.I)
# "Date"/"Period" stop the name even without a colon; "Class"/"Teacher" only with one
# (so a student or teacher literally named e.g. "Teacher" isn't truncated).
STOP_LABELS = re.compile(r"^(date|period|hour|block)[:\-_]*$|^(class|teacher|course):$", re.I)
HEADER_FRACTION = 0.25


def _alpha(t: str) -> str:
    return re.sub(r"[^a-z]", "", t.lower())


def _is_name_label(w: Word, line_first: bool, page_words: list[Word]) -> bool:
    """'Name:' as OCR reads handwriting: 'name.', 'nomei', 'flame:', 'Yameji'…

    Exact (after stripping punctuation) or close (≥ 80) counts anywhere in the header. Looser matches
    (≥ 55) must be the first word of their line AND have a Period/Date-like label within the next
    12% of the page below, so an essay line starting with "Same…" doesn't start a new paper."""
    t = _alpha(w["text"])
    if not t or w["bbox"][1] > HEADER_FRACTION:
        return False
    if NAME_LABEL.match(w["text"]) or fuzz.ratio(t, "name") >= 80:
        return True
    if not line_first or fuzz.ratio(t, "name") < 55:
        return False
    y = w["bbox"][3]
    return any(0 <= o["bbox"][1] - y <= 0.12 and max(fuzz.ratio(_alpha(o["text"]), "period"),
                                                       fuzz.ratio(_alpha(o["text"]), "date")) >= 60
               for o in page_words if o["line_id"] != w["line_id"])


def _find_name(page_words: list[Word]) -> tuple[str, list[Word]] | None:
    for i, w in enumerate(page_words):
        line_first = i == 0 or page_words[i - 1]["line_id"] != w["line_id"]
        if not _is_name_label(w, line_first, page_words):
            continue
        name_words = []
        for nxt in page_words[i + 1 :]:
            if nxt["line_id"] != w["line_id"] or STOP_LABELS.match(nxt["text"]):
                break
            if not re.search(r"[A-Za-z0-9]", nxt["text"]):  # blank underline / stray punctuation
                continue
            name_words.append(nxt)
        name = " ".join(re.sub(r"^[^\w]+|[^\w]+$", "", x["text"]) for x in name_words).strip()
        if not name:
            # "Name: Kyle" read as one token ("nameike"): the letters after the label are the name
            m = re.match(r"^\W*[a-z]{3}[a-z]?[:.;_\-]*\s*(.+)$", w["text"], re.I)
            rest = re.sub(r"\W+", "", m.group(1)) if m and len(_alpha(w["text"])) > 5 else ""
            name = rest[1:] if rest[:1].lower() == "e" and len(rest) > 3 else rest   # "nam|eike" → "ike"
        return name, name_words or [w]
    return None


def _split(words: list[Word], n_pages: int) -> list[tuple[list[int], str, list[Word]]]:
    """Returns [(pages, raw_name, name_words)]."""
    by_page: dict[int, list[Word]] = {p: [] for p in range(n_pages)}
    for w in words:
        by_page[w["page"]].append(w)

    groups: list[tuple[list[int], str, list[Word]]] = []
    for p in range(n_pages):
        found = _find_name(by_page[p])
        if found or not groups:
            raw, nwords = found if found else ("", [])
            groups.append(([p], raw, nwords))
        else:
            groups[-1][0].append(p)
    return groups


def name_score(written: str, roster_name: str, *_: object) -> float:
    """thefuzz score, but a first-name-only roster entry ("James") matches "James Smith" at 100."""
    base = fuzz.token_sort_ratio(written, roster_name)
    rn = roster_name.split(" (")[0]          # strip the "(Period 2)" disambiguator
    if len(rn.split()) == 1:
        base = max(base, max((fuzz.ratio(t, rn.lower()) for t in written.lower().split()), default=0))
    return base


def _roster(state: GraderState) -> list[dict]:
    """All students across every period tab; a match also tells us the period."""
    return course.students(state.get("course_dir"))


@traced("split_and_identify")
def split_and_identify(state: GraderState) -> dict:
    everyone = _roster(state)
    roster = [s for s in everyone if s.get("job") != state.get("job_id")]   # see NOTE above
    # Same name in two periods is ambiguous → disambiguate the key with the period.
    counts: dict[str, int] = {}
    for s in roster:
        counts[s["name"]] = counts.get(s["name"], 0) + 1
    by_name = {(s["name"] if counts[s["name"]] == 1 else f'{s["name"]} ({s["period"]})'): s for s in roster}
    by_id = {s["id"]: s for s in everyone}

    submissions: dict[str, Submission] = {}
    annotations: list[Annotation] = []

    for k, (pages, raw_name, name_words) in enumerate(_split(state["words"], len(state["pages"]))):
        sid = f"sub-{k:03d}"
        sub: Submission = {"submission_id": sid, "pages": pages, "raw_name": raw_name}

        if name_words:
            box = union([w["bbox"] for w in name_words])
            sub["name_bbox"], sub["name_page"] = box, name_words[0]["page"]
            annotations.append(
                emit_annotation(
                    {
                        "id": ann_id(sid, "name"),
                        "submission_id": sid,
                        "page": name_words[0]["page"],
                        "kind": "name_field",
                        "boxes": [box],
                        "label": "name?",
                        "detail": f'OCR read: "{raw_name or "(blank)"}"',
                    }
                )
            )

        matches = process.extract(raw_name, list(by_name), scorer=name_score, limit=3) if raw_name else []
        best_name, best_score = (matches[0][0], matches[0][1]) if matches else (None, 0)

        if best_name and best_score >= settings.name_match_threshold:
            st = by_name[best_name]
            sub.update(student_id=st["id"], student_name=st["name"], period=st.get("period"),
                       name_confidence=best_score, name_source="fuzzy")
        else:
            # ---- Human-in-the-loop: pause the graph until the teacher answers ----
            answer = interrupt(
                {
                    "kind": "identify_student",
                    "submission_id": sid,
                    "raw_name": raw_name,
                    "confidence": best_score,
                    "page": sub.get("name_page", pages[0]),
                    "bbox": sub.get("name_bbox"),
                    "candidates": [
                        {"student_id": by_name[n]["id"], "name": n, "score": s} for n, s in matches
                    ],
                    "roster": [{"student_id": s["id"], "name": s["name"], "period": s.get("period")} for s in everyone],
                    "periods": sorted({s.get("period") or "" for s in everyone} - {""}),
                }
            )
            # answer: {"student_id": "..."} | {"new_student": {"name", "period"}} | {"student_name": "free text"}
            if isinstance(answer, dict) and isinstance(answer.get("new_student"), dict):
                new = answer["new_student"]
                st = gradebook.add_student(state.get("course_dir"), name=new.get("name", ""),
                                           period=new.get("period", ""), job=state.get("job_id"), exist_ok=True)
                emit({"type": "log", "message": f"{sid}: added {st['name']} ({st['period'] or 'no period'}) to the gradebook"})
            else:
                st = by_id.get(answer.get("student_id", "")) if isinstance(answer, dict) else None
            if st:
                sub.update(student_id=st["id"], student_name=st["name"], period=st.get("period"))
            else:
                typed = answer.get("student_name") if isinstance(answer, dict) else str(answer)
                sub.update(student_id=None, student_name=typed, period=None)
            sub.update(name_confidence=100.0, name_source="teacher")

        emit({"type": "submission", "submission": sub})
        submissions[sid] = sub

    queue = list(submissions)
    return {
        "submissions": submissions,
        "annotations": annotations,
        "queue": queue,
        "current_id": queue[0] if queue else None,
    }
