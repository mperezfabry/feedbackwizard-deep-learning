"""Node 6 — the main LLM call (the other is verify_ocr's rare OCR fallback): turn scores + errors + standards into a feedback paragraph.

Uses structured outputs so the three required parts come back as separate fields.
The API call itself lives in app/llm.py.
Set USE_LLM=0 to use a deterministic template instead (offline demos / tests).
"""

from __future__ import annotations

import json

from app import gradebook
from app.config import settings
from app import profile
from app.llm import claude_json
from app.nodes.common import assignment, current, emit, traced
from app.state import GradeRow, GraderState, Submission

SYSTEM = (
    "You are a specific, constructive classroom teacher writing feedback on a student's graded work. "
    "Write at the student's level, in second person; the tone instructions below set how gentle or strict to be. "
    "Ground every claim in the "
    "scores, evidence sentences, and errors provided; never invent details about the work. "
    "Ignore spelling issues marked as OCR artifacts — those were scanner errors, not the student's."
)

FEEDBACK_SCHEMA = {
    "type": "object",
    "properties": {
        "understanding": {"type": "string", "description": "2-3 sentences evaluating the student's understanding."},
        "extension": {"type": "string", "description": "1-2 concrete recommendations to extend their learning."},
        "praise": {"type": "string", "description": "1-2 sentences of specific, genuine praise."},
    },
    "required": ["understanding", "extension", "praise"],
    "additionalProperties": False,
}


def _facts(sub: Submission, spec: dict) -> dict:
    facts: dict = {
        "assignment": spec["title"],
        "prompt": spec.get("prompt"),
        "score": sub.get("score"),
        "max_score": sub.get("max_score"),
    }
    if sub.get("mcq"):
        facts["missed_questions"] = [
            {"q": i["question"], "marked": i["marked"], "expected": i["expected"]} for i in sub["mcq"] if not i["correct"]
        ]
        facts["topics"] = spec.get("question_topics")  # optional {"1": "mitosis", ...}
    if sub.get("essay"):
        e = sub["essay"]
        facts["criteria"] = e["criteria"]
        facts["thesis"] = {"sentence": e.get("thesis_sentence"), "similarity_to_prompt": e.get("thesis_score")}
        if e["mode"] == "standard":
            facts["standard"] = {"id": e.get("standard_id"), "text": e.get("standard_text")}
    if sub.get("spelling"):
        facts["student_spelling_errors"] = [
            f'{i["original"]} → {i["suggestion"]}' for i in sub["spelling"] if i["verdict"] == "student_error"
        ][:15]
    return facts


def _template(facts: dict) -> dict:
    return {
        "understanding": f"You earned {facts['score']} of {facts['max_score']} points on {facts['assignment']}.",
        "extension": "Review the items marked on your paper and try one more practice problem on each.",
        "praise": "Thank you for completing the whole assignment — your effort shows.",
    }


def _llm(facts: dict, grading: dict | None = None) -> dict:
    out = claude_json(
        system=SYSTEM + " " + profile.tone(grading),
        content="Grading results (JSON):\n" + json.dumps(facts, indent=2),
        schema=FEEDBACK_SCHEMA,
        purpose="Feedback (using template instead)",
    )
    return out or _template(facts)


@traced("generate_feedback")
def generate_feedback(state: GraderState) -> dict:
    sub = current(state)
    sid = sub["submission_id"]
    spec = assignment(state, sub["assignment_id"])
    facts = _facts(sub, spec)

    parts = _llm(facts, state.get("grading")) if settings.use_llm else _template(facts)
    feedback = f'{parts["understanding"]} {parts["extension"]} {parts["praise"]}'

    score, max_score = float(sub.get("score", 0)), float(sub.get("max_score", 0))
    row: GradeRow = {
        "period": sub.get("period") or "",
        "student_id": sub.get("student_id") or "",
        "student_name": sub.get("student_name") or sub.get("raw_name", ""),
        "assignment_id": sub["assignment_id"] or "",
        "score": score,
        "max_score": max_score,
        "percent": round(100 * score / max_score, 1) if max_score else 0.0,
        "feedback": feedback,
    }
    emit({"type": "submission", "submission": {"submission_id": sid, "feedback": feedback, "feedback_parts": parts}})
    emit({"type": "result", "row": row})
    if gradebook.record_result(state.get("course_dir"), row, state.get("job_id", "")):
        emit({"type": "log", "message": f"{sid}: score saved to the gradebook"})
    return {"submissions": {sid: {"feedback": feedback}}, "results": [row]}
