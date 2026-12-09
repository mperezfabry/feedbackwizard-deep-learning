"""Assemble the LangGraph pipeline.

    START → ingest_and_ocr → split_and_identify ─┐   (HITL: low-confidence name)
                                                 ▼
             ┌──────────────► personal_ocr            (student has a handwriting model? read again with it)
             │                   ▼
             │                verify_ocr              (unreadable? → de-identified copy to Claude)
             │                   ▼
             │             classify_assignment        (HITL: low-confidence type)
             │                   │            │
             │              mcq  ▼            ▼  essay
             │   grade_multiple_choice   spell_check_filter
             │                   │            ▼
             │                   │     rubric_or_rag_eval
             │                   ▼            │
             │              generate_feedback ◄┘
             │                   ▼
             └── more ──── next_submission ── done ──► export_csv → END

Submissions are graded one at a time (a loop, not a parallel fan-out) so the
live demo shows one paper being marked at a time and HITL pauses are serial.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.nodes import (
    classify_assignment,
    export_csv,
    generate_feedback,
    grade_multiple_choice,
    ingest_and_ocr,
    personal_ocr,
    rubric_or_rag_eval,
    spell_check_filter,
    split_and_identify,
    verify_ocr,
)
from app.nodes.common import emit
from app.state import GraderState


def next_submission(state: GraderState) -> dict:
    queue, cur = state.get("queue", []), state.get("current_id")
    i = queue.index(cur) + 1 if cur in queue else len(queue)
    nxt = queue[i] if i < len(queue) else None
    emit({"type": "current", "submission_id": nxt})
    return {"current_id": nxt}


def route_after_split(state: GraderState) -> str:
    return "personal_ocr" if state.get("current_id") else "export_csv"


def route_by_type(state: GraderState) -> str:
    sub = state["submissions"][state["current_id"]]
    return "grade_multiple_choice" if sub.get("assignment_type") == "mcq" else "spell_check_filter"


def route_more(state: GraderState) -> str:
    return "personal_ocr" if state.get("current_id") else "export_csv"


def build_graph(checkpointer=None):
    g = StateGraph(GraderState)
    g.add_node("ingest_and_ocr", ingest_and_ocr)
    g.add_node("split_and_identify", split_and_identify)
    g.add_node("personal_ocr", personal_ocr)
    g.add_node("verify_ocr", verify_ocr)
    g.add_node("classify_assignment", classify_assignment)
    g.add_node("grade_multiple_choice", grade_multiple_choice)
    g.add_node("spell_check_filter", spell_check_filter)
    g.add_node("rubric_or_rag_eval", rubric_or_rag_eval)
    g.add_node("generate_feedback", generate_feedback)
    g.add_node("next_submission", next_submission)
    g.add_node("export_csv", export_csv)

    g.add_edge(START, "ingest_and_ocr")
    g.add_edge("ingest_and_ocr", "split_and_identify")
    g.add_conditional_edges("split_and_identify", route_after_split, ["personal_ocr", "export_csv"])
    g.add_edge("personal_ocr", "verify_ocr")
    g.add_edge("verify_ocr", "classify_assignment")
    g.add_conditional_edges("classify_assignment", route_by_type, ["grade_multiple_choice", "spell_check_filter"])
    g.add_edge("grade_multiple_choice", "generate_feedback")
    g.add_edge("spell_check_filter", "rubric_or_rag_eval")
    g.add_edge("rubric_or_rag_eval", "generate_feedback")
    g.add_edge("generate_feedback", "next_submission")
    g.add_conditional_edges("next_submission", route_more, ["personal_ocr", "export_csv"])
    g.add_edge("export_csv", END)

    # A checkpointer is required for interrupt()/resume. Swap for SqliteSaver/PostgresSaver to survive restarts.
    return g.compile(checkpointer=checkpointer or InMemorySaver())


checkpointer = InMemorySaver()
graph = build_graph(checkpointer)
