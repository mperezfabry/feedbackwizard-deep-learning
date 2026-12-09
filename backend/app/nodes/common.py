"""Helpers shared by every node: streaming events, bbox math, data loading."""

from __future__ import annotations

import functools
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from langgraph.config import get_stream_writer

from app import course
from app.config import settings
from app.state import Annotation, BBox, GraderState, Submission, Word


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #
def emit(event: dict[str, Any]) -> None:
    """Push a custom event onto the LangGraph "custom" stream (→ SSE → UI)."""
    try:
        get_stream_writer()(event)
    except Exception:  # called outside a graph run (unit tests)
        pass


def emit_annotation(ann: Annotation, pace: bool = True) -> Annotation:
    emit({"type": "annotation", "annotation": ann})
    if pace and settings.demo_markup_delay:
        time.sleep(settings.demo_markup_delay)
    return ann


def traced(node_name: str) -> Callable:
    """Decorator: emit node start/end events so the UI can show pipeline progress."""

    def deco(fn: Callable[[GraderState], dict]) -> Callable[[GraderState], dict]:
        @functools.wraps(fn)
        def wrapper(state: GraderState) -> dict:
            sid = state.get("current_id")
            emit({"type": "node", "node": node_name, "status": "start", "submission_id": sid})
            out = fn(state)
            emit({"type": "node", "node": node_name, "status": "end", "submission_id": sid})
            return out

        return wrapper

    return deco


def ann_id(*parts: Any) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Submission / word helpers
# --------------------------------------------------------------------------- #
def current(state: GraderState) -> Submission:
    sid = state.get("current_id")
    if not sid:
        raise RuntimeError("No current submission")
    return state["submissions"][sid]


def words_for(state: GraderState, sub: Submission, *, body: bool = False) -> list[Word]:
    """This paper's OCR words. body=True drops the Name / Period / Date header (the same band that's
    blacked out before anything goes to Claude), so the header isn't spell-checked, picked as the
    thesis, or scored as essay text. Classification keeps it: printed titles live up there."""
    pages = set(sub.get("pages", []))
    words = [w for w in state.get("words", []) if w["page"] in pages]
    if body and sub.get("name_bbox") is not None:
        from app.nodes.verify_ocr import _in_band, _name_band

        band = _name_band(sub, words)
        words = [w for w in words if not _in_band(w, band)]
    return words


def union(boxes: list[BBox]) -> BBox:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def line_boxes(words: list[Word]) -> list[BBox]:
    """One box per text line covered by `words` (so highlights wrap like a highlighter)."""
    by_line: dict[str, list[BBox]] = defaultdict(list)
    for w in words:
        by_line[w["line_id"]].append(w["bbox"])
    return [union(bs) for bs in by_line.values()]


def join_words(words: list[Word]) -> tuple[str, list[tuple[int, int]]]:
    """Rebuild text and remember each word's (start, end) char span for sentence→bbox mapping."""
    parts, spans, pos, last_line = [], [], 0, None
    for w in words:
        sep = "" if not parts else ("\n" if w["line_id"] != last_line else " ")
        pos += len(sep)
        parts.append(sep + w["text"])
        spans.append((pos, pos + len(w["text"])))
        pos += len(w["text"])
        last_line = w["line_id"]
    return "".join(parts), spans


# --------------------------------------------------------------------------- #
# Data files
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=8)
def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assignments(state: GraderState) -> list[dict]:
    return course.assignments(state.get("course_dir"))


def assignment(state: GraderState, assignment_id: str) -> dict:
    return course.assignment(assignment_id, state.get("course_dir"))
