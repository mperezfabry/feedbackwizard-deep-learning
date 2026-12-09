"""Node 2a — second OCR pass with the student's own handwriting model (app/handwriting.py).

Runs once per paper, right after the first pass found WHO wrote it. If that student has a trained
handwriting model, every handwritten line of the paper (the lines the generic TrOCR read; printed
text and answer lists are left alone) is cropped again from the page image and re-read with the
student's LoRA adapter. The line boxes stay the same, so markup still lands on the right words.

Where it runs: on the laptop GPU worker if one is set up (task kind "lines"), else here.
Skipped when the paper was already read with the current version of the model (re-grade).
Logged: mean confidence of those lines, generic model → personal model.
"""

from __future__ import annotations

from app import handwriting, profile, worker_queue
from app.config import settings
from app.nodes.common import current, emit, traced, union
from app.state import GraderState, Word


def _mean(ws: list[Word]) -> float:
    return sum(w["confidence"] for w in ws) / len(ws) if ws else 0.0


@traced("personal_ocr")
def personal_ocr(state: GraderState) -> dict:
    sub = current(state)
    sid, student = sub["submission_id"], sub.get("student_id")
    course_dir = state.get("course_dir")
    info = handwriting.model_info(student, course_dir) if student else None
    if not info:
        return {}
    version = info["version"]
    if (sub.get("ocr_personal") or {}).get("version") == version:
        return {}

    pages = set(sub["pages"])
    groups: dict[str, list[Word]] = {}
    for w in state["words"]:
        if w["page"] in pages and w.get("reader") == "trocr":
            groups.setdefault(w["line_id"], []).append(w)
    if not groups:
        emit({"type": "log", "message": f"{sid}: {sub.get('student_name')} has a handwriting model, but no "
                                        "handwritten lines were found to re-read"})
        return {}

    by_page: dict[int, list[dict]] = {}
    for lid, ws in groups.items():
        by_page.setdefault(ws[0]["page"], []).append(
            {"line_id": lid, "bbox": list(union([w["bbox"] for w in ws])), "boxes": [list(w["bbox"]) for w in ws]})
    page_info = {p["page_index"]: p for p in state["pages"]}
    results: dict[str, dict] = {}
    path = handwriting.adapter_path(student, version, course_dir)

    def local(p: int) -> None:
        results.update(handwriting.read_lines_personal(page_info[p]["image_path"], by_page[p], student, version, path))

    todo = sorted(by_page)
    if settings.worker_token:
        when_offline = profile.processing()["when_gpu_offline"]
        if worker_queue.online() or when_offline == "wait":
            items = [{"page_index": p, "image_url": page_info[p]["image_url"],
                      "task": {"kind": "lines", "lines": by_page[p], "student_id": student, "version": version}}
                     for p in todo]

            def got(item: dict, r: dict) -> None:
                if r.get("error"):
                    emit({"type": "log", "level": "warn", "message": f"GPU worker failed ({r['error']}); "
                                                                     "re-reading here"})
                    local(item["page_index"])
                else:
                    results.update(r["lines"])

            todo = worker_queue.run(state["job_id"], items, give_up_when_offline=when_offline == "cpu", on_result=got)
    for p in todo:
        local(p)

    before = _mean([w for ws in groups.values() for w in ws])
    words: list[Word] = []
    done: set[str] = set()
    for w in state["words"]:
        lid = w["line_id"]
        if lid not in results:
            words.append(w)
        elif lid not in done:                       # replace the whole line, in place
            done.add(lid)
            r = results[lid]
            for text, box in r["words"]:
                words.append({"index": 0, "page": w["page"], "text": text, "bbox": tuple(box),
                              "confidence": r["confidence"], "line_id": lid, "reader": "personal"})
    for i, w in enumerate(words):
        w["index"] = i
    after = _mean([w for w in words if w.get("reader") == "personal" and w["page"] in pages])

    patch = {"ocr_personal": {"version": version, "trained": info.get("trained"), "lines": len(results),
                              "confidence_before": round(before, 3), "confidence_after": round(after, 3)}}
    emit({"type": "log", "message": f"{sid}: re-read {len(results)} handwritten lines with {sub.get('student_name')}'s "
                                    f"handwriting model — mean confidence {before:.2f} (generic) → {after:.2f} (personal)"})
    emit({"type": "submission", "submission": {"submission_id": sid, **patch}})
    return {"words": words, "submissions": {sid: patch}}
