"""Node 3 — classify which gradebook assignment a submission belongs to.

TF-IDF (word 1-2 grams + char 3-5 grams, which tolerate OCR noise) feeding a
multinomial Logistic Regression. Training data = the `exemplars` app/course.py builds for
each assignment from the course files (title, prompt .txt, answer-key / rubric text). Trained
lazily at run time and cached by those exemplars, so editing a course file retrains it.
Low max-probability → `interrupt()` for the teacher to pick the assignment, or to say "none of
these" and create a new one in the built-in gradebook (app/gradebook.py) on the spot.

Papers the teacher labels become extra exemplars for the REST OF THIS RUN (state["taught"], held in
the run's memory, never written to disk), so a stack of 30 copies of a brand-new assignment asks once,
not 30 times.

Shortcut before the model: if an assignment's title appears (fuzzy ≥ 90) in the
top 20% of the first page, take it — a printed title is the strongest signal.
Second shortcut: a page that is mostly "1. A, 2. C, ..." pairs is the multiple-choice
test, when the gradebook has exactly one MCQ assignment.
"""

from __future__ import annotations

import functools

from langgraph.types import interrupt
from thefuzz import fuzz

from app import gradebook
from app.config import settings
from app.nodes.grade_multiple_choice import count_written_pairs
from app import course
from app.nodes.common import assignments, current, emit, join_words, traced, words_for
from app.state import GraderState


@functools.lru_cache(maxsize=4)
def _train(gradebook_key: str, assignments: tuple[tuple[str, tuple[str, ...]], ...]):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.feature_extraction.text import TfidfVectorizer

    X, y = [], []
    for aid, exemplars in assignments:
        for text in exemplars:
            X.append(text)
            y.append(aid)
    if len(set(y)) < 2:
        return None  # nothing to discriminate between
    model = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        ),
        LogisticRegression(max_iter=1000, C=10.0),
    )
    model.fit(X, y)
    return model


@traced("classify_assignment")
def classify_assignment(state: GraderState) -> dict:
    sub = current(state)
    sid = sub["submission_id"]
    if state.get("regrade") and sub.get("assignment_id"):    # re-grade: keep last run's (teacher-confirmed) choice
        return {}
    words = words_for(state, sub)
    text, _ = join_words(words)

    all_assignments = assignments(state)
    by_id = {a["id"]: a for a in all_assignments}
    taught = state.get("taught") or {}
    key = tuple((a["id"], tuple(a.get("exemplars", [])) + tuple(taught.get(a["id"], []))) for a in all_assignments)
    model = _train(state.get("course_dir", ""), key)

    first = sub["pages"][0]
    header = " ".join(w["text"] for w in words if w["page"] == first and w["bbox"][1] < 0.2)
    title_hits = sorted(
        ((fuzz.partial_ratio(a["title"].lower(), header.lower()), a["id"]) for a in all_assignments
         if len(a["title"]) >= 6),
        reverse=True,
    )

    if title_hits and title_hits[0][0] >= 90 and (len(title_hits) == 1 or title_hits[1][0] < title_hits[0][0]):
        ranked, by_title = [(title_hits[0][1], 0.95)], True
        emit({"type": "log", "message": f"{sid}: title found in header → {title_hits[0][1]}"})
    elif len(mcqs := [a for a in all_assignments if a["type"] == "mcq"]) == 1 and count_written_pairs(words) >= max(
        5, len(mcqs[0]["answer_key"]) // 2
    ):
        ranked, by_title = [(mcqs[0]["id"], 0.95)], False
        emit({"type": "log", "message": f"{sid}: page is a list of numbered answers → {mcqs[0]['id']}"})
    elif model is None and not by_id:
        ranked, by_title = [(None, 0.0)], False            # empty gradebook → the teacher has to add one
    elif model is None:
        ranked, by_title = [(next(iter(by_id)), 1.0)], False
    else:
        by_title = False
        probs = model.predict_proba([text])[0]
        ranked = sorted(zip(model.classes_, probs), key=lambda t: -t[1])

    best_id, best_p = ranked[0]
    emit({"type": "log", "message": f"{sid}: classified as {best_id} (p={best_p:.2f})"})

    taught_patch: dict = {}
    if best_id is not None and best_p >= settings.classify_threshold:
        chosen, source = best_id, ("title" if by_title else "model")
    else:
        answer = interrupt(
            {
                "kind": "classify_assignment",
                "submission_id": sid,
                "student_name": sub.get("student_name"),
                "page": sub["pages"][0],
                "confidence": float(best_p),
                "candidates": [
                    {"assignment_id": a, "title": by_id[a]["title"], "probability": float(p)}
                    for a, p in ranked[:5] if a is not None
                ],
                "assignments": [{"assignment_id": a["id"], "title": a["title"]} for a in all_assignments],
                "rubric_files": course.rubric_files(state.get("course_dir")),
            }
        )
        if isinstance(answer, dict) and answer.get("new_assignment"):
            spec = dict(answer["new_assignment"])
            rec = gradebook.add_assignment(state.get("course_dir"), source="scan", **spec)
            emit({"type": "log", "message": f"{sid}: added a new assignment to the gradebook: {rec['title']}"})
            by_id = {a["id"]: a for a in assignments(state)}       # reload: the course fingerprint changed
            chosen = rec["id"]
        else:
            chosen = answer["assignment_id"] if isinstance(answer, dict) else str(answer)
        source = "teacher"
        taught_patch = {"taught": {chosen: [text]}}

    patch = {
        "text": text,
        "assignment_id": chosen,
        "assignment_type": by_id[chosen]["type"],
        "classify_confidence": float(best_p) if source == "model" else 1.0,
        "classify_source": source,
    }
    emit({"type": "submission", "submission": {"submission_id": sid, **patch}})
    return {"submissions": {sid: patch}, **taught_patch}
