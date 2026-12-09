"""Node 4b — SymSpell spell check that separates OCR hallucinations from student errors.

For each out-of-dictionary word we ask: "can a *known OCR glyph confusion*
(rn↔m, cl↔d, vv↔w, 0↔o, 1↔l, ...) turn this into a real word?"

    ocr_likelihood = 0.6 * confusion_hit + 0.4 * (1 - ocr_confidence_scaled)

* confusion_hit  — 1 if applying one confusion substitution yields a dictionary
                   word (the scanner, not the student, most likely garbled it)
* ocr_confidence — the OCR engine's own per-word confidence (TrOCR: mean token probability),
                   scaled so 1.0 = at/above OCR_CONFIDENCE_FLOOR … 0 = fully unsure

Note: with these weights the confidence term (≤ 0.4) can't reach 0.5 alone, so the confusion
match decides the verdict — see docs/MODELS.md §6 before re-weighting.

≥ 0.5 → "ocr_error": silently corrected, grey dotted markup, NOT penalized.
< 0.5 → "student_error": red-pen "sp." markup, counted against conventions.
"""

from __future__ import annotations

import functools
import re

from app import course
from app.config import settings
from app.nodes.common import ann_id, current, emit, emit_annotation, traced, words_for
from app.state import Annotation, GraderState, SpellingIssue

# Pairs are applied in both directions.
OCR_CONFUSIONS: list[tuple[str, str]] = [
    ("rn", "m"), ("cl", "d"), ("vv", "w"), ("li", "h"), ("ri", "n"), ("in", "m"),
    ("0", "o"), ("1", "l"), ("1", "i"), ("l", "i"), ("5", "s"), ("8", "b"),
    ("6", "b"), ("e", "c"), ("u", "v"), ("ii", "u"), ("nn", "m"), ("t", "f"),
]
WORD_RE = re.compile(r"^[\"'(\[]*([A-Za-z0-9][A-Za-z0-9'\-]*[A-Za-z0-9]|[A-Za-z])[\"')\].,;:!?]*$")


@functools.lru_cache(maxsize=1)
def _symspell():
    from importlib.resources import files

    from symspellpy import SymSpell

    sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    sym.load_dictionary(str(files("symspellpy") / "frequency_dictionary_en_82_765.txt"), term_index=0, count_index=1)
    return sym


_VOCAB: set[str] = set()


def _course_vocab(course_dir: str | None) -> set[str]:
    """Words from titles, prompts, rubrics, standards and roster names (domain terms like 'tradeoff', 'OCR')."""
    c = course.load(course_dir)
    texts = [s["name"] for s in c["students"]] + [s["text"] for s in c["standards"]]
    for a in c["assignments"]:
        texts += [a["title"], a.get("prompt") or ""]
        for crit in (a.get("rubric") or {}).get("criteria", []):
            texts += [crit["name"], *crit.get("levels", {}).values()]
    return {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z'\-]+", " ".join(texts))}


def _known(word: str) -> bool:
    if word in _symspell().words:
        return True
    # course vocabulary, tolerant of simple inflections ("tradeoff" ↔ "tradeoffs")
    return any(v in _VOCAB for v in (word, word + "s", word + "es", word.removesuffix("s"), word.removesuffix("es")))


def _confusion_fix(word: str) -> str | None:
    """Return a dictionary word reachable by ONE OCR confusion substitution, if any."""
    for a, b in OCR_CONFUSIONS:
        for src, dst in ((a, b), (b, a)):
            start = word.find(src)
            while start != -1:
                cand = word[:start] + dst + word[start + len(src) :]
                if _known(cand):
                    return cand
                start = word.find(src, start + 1)
    return None


def classify_error(token: str, ocr_confidence: float) -> SpellingIssue | None:
    from symspellpy import Verbosity

    word = token.lower()
    if _known(word):
        return None
    fix = _confusion_fix(word)
    sugg = _symspell().lookup(word, Verbosity.CLOSEST, max_edit_distance=2)
    suggestion = fix or (sugg[0].term if sugg else None)
    if not suggestion:
        return None  # unknown word with no close match (jargon, names) — leave alone

    floor = settings.ocr_confidence_floor
    conf_term = max(0.0, min(1.0, (1 - ocr_confidence) / (1 - floor))) if floor < 1 else 0.0
    likelihood = 0.6 * (1.0 if fix else 0.0) + 0.4 * conf_term
    dist = next((s.distance for s in sugg if s.term == suggestion), len(word))
    return {
        "word_index": -1,
        "original": token,
        "suggestion": suggestion,
        "edit_distance": dist,
        "verdict": "ocr_error" if likelihood >= 0.5 else "student_error",
        "ocr_likelihood": round(likelihood, 3),
    }


@traced("spell_check_filter")
def spell_check_filter(state: GraderState) -> dict:
    sub = current(state)
    sid = sub["submission_id"]
    words = words_for(state, sub, body=True)
    _VOCAB.clear()
    _VOCAB.update(_course_vocab(state.get("course_dir")))

    issues: list[SpellingIssue] = []
    annotations: list[Annotation] = []
    corrected: dict[int, str] = {}
    prev_text = "."

    for w in words:
        m = WORD_RE.match(w["text"])
        if not m:
            prev_text = w["text"]
            continue
        token = m.group(1)
        sentence_start = prev_text.endswith((".", "!", "?"))
        prev_text = w["text"]
        # Skip numbers, initials, and capitalized mid-sentence words (likely proper nouns).
        if token.isdigit() or len(token) <= 2 or (token[0].isupper() and not sentence_start):
            continue

        issue = classify_error(token, w["confidence"])
        if not issue:
            continue
        issue["word_index"] = w["index"]
        issues.append(issue)
        if issue["verdict"] == "ocr_error":
            corrected[w["index"]] = w["text"].replace(token, issue["suggestion"])

        is_ocr = issue["verdict"] == "ocr_error"
        annotations.append(
            emit_annotation(
                {
                    "id": ann_id(sid, "sp", w["index"]),
                    "submission_id": sid,
                    "page": w["page"],
                    "kind": "ocr_suspect" if is_ocr else "misspelling",
                    "boxes": [w["bbox"]],
                    "label": "" if is_ocr else "sp.",
                    "detail": (
                        f'Scanner likely misread "{token}" → "{issue["suggestion"]}" (not penalized)'
                        if is_ocr
                        else f'"{token}" → "{issue["suggestion"]}"'
                    ),
                }
            )
        )

    corrected_text = " ".join(corrected.get(w["index"], w["text"]) for w in words)
    n_student = sum(i["verdict"] == "student_error" for i in issues)
    emit({"type": "log", "message": f"{sid}: {n_student} spelling errors, {len(issues) - n_student} OCR artifacts"})
    return {"submissions": {sid: {"spelling": issues, "corrected_text": corrected_text}}, "annotations": annotations}
