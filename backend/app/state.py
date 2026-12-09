"""LangGraph state schema for the grading pipeline.

Coordinate convention (shared with the frontend): every bounding box is
NORMALIZED to the page, i.e. (x0, y0, x1, y1) in [0, 1] with the origin at the
top-left. The OCR providers convert from their native units (inches, points,
pixels) so the UI can overlay markups on an image of any resolution.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 (normalized 0..1)


# --------------------------------------------------------------------------- #
# OCR primitives
# --------------------------------------------------------------------------- #
class PageInfo(TypedDict):
    page_index: int          # 0-based
    image_path: str          # rendered PNG on disk (served to the UI)
    image_url: str           # URL the frontend loads
    width_px: int
    height_px: int


class Word(TypedDict):
    index: int               # global word index across the document
    page: int
    text: str
    bbox: BBox
    confidence: float        # OCR confidence 0..1 (1.0 for born-digital text)
    line_id: str             # f"{page}:{line_no}" — used to merge boxes per line
    reader: NotRequired[str] # "trocr" (handwriting) | "doctr" (printed) | "answer_list" | "personal" | "claude"


# --------------------------------------------------------------------------- #
# UI markups ("red pen")
# --------------------------------------------------------------------------- #
AnnotationKind = Literal[
    "misspelling",      # genuine student spelling error (red underline)
    "ocr_suspect",      # probable OCR hallucination, auto-corrected (grey)
    "mcq_correct",      # green circle on a correctly filled bubble
    "mcq_incorrect",    # red X on a wrong bubble
    "mcq_answer",       # dashed circle showing the expected answer
    "thesis_weak",      # yellow highlight + margin note
    "thesis_strong",
    "highlight",
    "margin_note",
    "name_field",       # box around the detected student name
]


class Annotation(TypedDict):
    id: str                  # deterministic, so replays/resumes dedupe cleanly
    submission_id: str
    page: int
    kind: AnnotationKind
    boxes: list[BBox]        # one box per line the markup spans
    label: str               # short text shown on the page (e.g. "sp.", "✓")
    detail: NotRequired[str] # longer tooltip / margin text


# --------------------------------------------------------------------------- #
# Per-submission results
# --------------------------------------------------------------------------- #
class SpellingIssue(TypedDict):
    word_index: int
    original: str
    suggestion: str
    edit_distance: int
    verdict: Literal["ocr_error", "student_error"]
    ocr_likelihood: float    # 0..1, higher = more likely the scanner's fault


class MCQItem(TypedDict):
    question: str
    marked: str | None       # None = blank / ambiguous
    expected: str
    correct: bool
    fill_ratio: float


class CriterionScore(TypedDict):
    criterion_id: str
    name: str
    level: int               # rubric level 1..4 (4 = highest)
    weight_pct: float        # "Percentage of Total" from the rubric CSV
    score: float             # weight_pct * level / 4
    max_points: float        # == weight_pct
    evidence: str            # best-matching sentence from the essay


class EssayEval(TypedDict):
    mode: Literal["rubric", "standard"]
    criteria: list[CriterionScore]
    standard_id: NotRequired[str]
    standard_text: NotRequired[str]
    standard_similarity: NotRequired[float]
    standard_candidates: NotRequired[list[dict]]   # top-3 retrieved [{"id", "similarity"}]
    thesis_sentence: NotRequired[str]
    thesis_score: NotRequired[float]


class Submission(TypedDict, total=False):
    submission_id: str
    pages: list[int]
    # split_and_identify
    raw_name: str
    name_bbox: BBox
    name_page: int
    student_id: str | None
    student_name: str | None
    period: str | None               # gradebook tab the student was found on
    name_confidence: float           # 0..100 (thefuzz scale)
    name_source: Literal["fuzzy", "teacher"]
    # verify_ocr
    ocr_quality: dict                # {words, mean_confidence, unknown_share, checked_tokens, reasons}
    ocr_source: Literal["local", "claude"]
    ocr_personal: dict               # 2nd pass with the student's handwriting model: {version, lines,
                                     #   confidence_before, confidence_after}
    redacted_pdf_url: str            # the de-identified copy sent to Claude (only if the fallback ran)
    # classify_assignment
    text: str
    assignment_id: str | None
    assignment_type: Literal["mcq", "essay"] | None
    classify_confidence: float       # 0..1 (predict_proba)
    classify_source: Literal["title", "model", "teacher"]
    # graders
    mcq: list[MCQItem]
    spelling: list[SpellingIssue]
    corrected_text: str
    essay: EssayEval
    score: float
    max_score: float
    # generate_feedback
    feedback: str


class GradeRow(TypedDict):
    period: str
    student_id: str
    student_name: str
    assignment_id: str
    score: float
    max_score: float
    percent: float
    feedback: str


# --------------------------------------------------------------------------- #
# Reducers
# --------------------------------------------------------------------------- #
def merge_submissions(
    left: dict[str, Submission], right: dict[str, Submission]
) -> dict[str, Submission]:
    """Shallow-merge per submission so nodes can return partial updates."""
    out = dict(left or {})
    for sid, patch in (right or {}).items():
        out[sid] = {**out.get(sid, {}), **patch}  # type: ignore[typeddict-item]
    return out


def merge_annotations(left: list[Annotation], right: list[Annotation]) -> list[Annotation]:
    """Append, replacing any annotation with the same id (resume-safe)."""
    by_id = {a["id"]: a for a in (left or [])}
    for a in right or []:
        by_id[a["id"]] = a
    return list(by_id.values())


def merge_taught(left: dict[str, list[str]], right: dict[str, list[str]]) -> dict[str, list[str]]:
    """assignment_id → texts of papers the teacher labeled in THIS run (extra classifier exemplars)."""
    out = {k: list(v) for k, v in (left or {}).items()}
    for k, v in (right or {}).items():
        out.setdefault(k, [])
        out[k] += [t for t in v if t not in out[k]]
    return out


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #
class GraderState(TypedDict, total=False):
    # inputs
    job_id: str
    pdf_path: str
    course_dir: str                   # folder with gradebook .xlsx + CSVs (see app/course.py)

    # ingest_and_ocr
    pages: list[PageInfo]
    words: list[Word]

    # split_and_identify
    submissions: Annotated[dict[str, Submission], merge_submissions]
    queue: list[str]                  # submission ids in processing order
    current_id: str | None            # submission being graded right now

    # streamed to the UI and persisted in the checkpoint
    annotations: Annotated[list[Annotation], merge_annotations]

    # export
    results: Annotated[list[GradeRow], operator.add]
    csv_path: str
    grading: dict                    # profile snapshot at job start: {harshness, creativity}
    regrade: bool                    # re-grade of an earlier run: OCR / names / assignments are reused
    taught: Annotated[dict[str, list[str]], merge_taught]   # papers the teacher labeled this run (memory only)
    errors: Annotated[list[str], operator.add]
