"""Node 1 — render PDF pages to images and extract words + bounding boxes. Everything runs locally.

Providers (OCR_PROVIDER env var):
  * "auto"    — per page: use the PDF's text layer if it has one (typed/digital PDFs, exact),
                otherwise local OCR (scans). Default.
  * "local"   — docTR word boxes + TrOCR handwriting recognition on every page (app/ocr_local.py).
  * "pymupdf" — text layer only.
If local OCR of a paper turns out unreadable, `verify_ocr` (after the name split) can fall back to
Claude with a de-identified copy — see app/nodes/verify_ocr.py.
"""

from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.nodes.common import emit, traced
from app.state import GraderState, PageInfo, Word


def _render_pages(pdf_path: str, job_id: str) -> list[PageInfo]:
    import pymupdf

    out_dir = settings.jobs_dir / job_id / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[PageInfo] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=settings.render_dpi)
            path = out_dir / f"{i}.png"
            pix.save(path)
            info: PageInfo = {
                "page_index": i,
                "image_path": str(path),
                "image_url": f"{settings.public_base_url}/files/{job_id}/pages/{i}.png",
                "width_px": pix.width,
                "height_px": pix.height,
            }
            pages.append(info)
            emit({"type": "page", "page": info})  # UI can show the scan before OCR finishes
    return pages


def _ocr_pymupdf(pdf_path: str, pages: list[PageInfo], only: set[int] | None = None) -> list[Word]:
    import pymupdf

    words: list[Word] = []
    with pymupdf.open(pdf_path) as doc:
        for p, page in enumerate(doc):
            if only is not None and p not in only:
                continue
            W, H = page.rect.width, page.rect.height
            # (x0, y0, x1, y1, text, block_no, line_no, word_no)
            for x0, y0, x1, y1, text, block, line, _ in page.get_text("words", sort=True):
                words.append(
                    {
                        "index": len(words),
                        "page": p,
                        "text": text,
                        "bbox": (x0 / W, y0 / H, x1 / W, y1 / H),
                        "confidence": 1.0,
                        "line_id": f"{p}:{block}:{line}",
                    }
                )
    return words


def _ocr_local(pdf_path: str, pages: list[PageInfo], only: set[int] | None = None) -> list[Word]:
    """Read scanned pages: on the laptop GPU worker if one is set up (app/worker_queue.py), else here."""
    from app import ocr_local, profile, worker_queue

    todo = [p for p in pages if only is None or p["page_index"] in only]
    if not todo:
        return []
    words: list[Word] = []

    def done(info: PageInfo, tilt: int, page_words: list[Word], hand: int, where: str) -> None:
        if tilt:
            info["image_url"] = info["image_url"].split("?")[0] + f"?upright={tilt}"   # bust browser cache
            emit({"type": "log", "message": f"page {info['page_index'] + 1}: was turned {tilt}°, rotated upright"})
            emit({"type": "page", "page": info})
        words.extend(page_words)
        emit({"type": "log", "message": f"page {info['page_index'] + 1}: {len(page_words)} words "
                                        f"({hand} handwritten lines) — {where}"})

    if settings.worker_token:
        when_offline = profile.processing()["when_gpu_offline"]
        if worker_queue.online() or when_offline == "wait":
            if worker_queue.online():
                emit({"type": "log", "message": f"Reading {len(todo)} page(s) on the GPU worker "
                                                f"({worker_queue.status()['name']})"})
            else:
                emit({"type": "log", "level": "warn", "message": f"The GPU worker is offline — {len(todo)} page(s) "
                      "will wait until it connects (start it on the laptop; change this on the Profile page)"})

            def got(info: PageInfo, r: dict) -> None:
                if r.get("error"):                       # read that page here instead
                    emit({"type": "log", "level": "warn", "message": f"GPU worker failed on page "
                          f"{info['page_index'] + 1} ({r['error']}); reading it on the server"})
                    r = ocr_local.read_page(info)
                    done(info, r["tilt"], r["words"], r["handwritten_lines"], "server CPU")
                    return
                ocr_local.apply_rotation(info, int(r.get("tilt", 0)))
                done(info, int(r.get("tilt", 0)), r["words"], r.get("handwritten_lines", 0),
                     f"GPU worker ({r.get('device', '?')})")

            job_id = Path(todo[0]["image_path"]).parent.parent.name
            left = worker_queue.run(job_id, todo, give_up_when_offline=when_offline == "cpu", on_result=got)
            if left:
                emit({"type": "log", "level": "warn", "message": f"GPU worker went offline — reading the "
                                                                f"other {len(left)} page(s) on the server CPU"})
            todo = [p for p in todo if p["page_index"] in set(left)]
        else:
            emit({"type": "log", "level": "warn", "message": "GPU worker offline — reading on the server CPU (slow)"})

    if todo:
        emit({"type": "log", "message": f"Local OCR on {len(todo)} scanned page(s) — first run downloads the models"})
    for info in todo:
        r = ocr_local.read_page(info)
        done(info, r["tilt"], r["words"], r["handwritten_lines"], "server CPU" if r["device"] == "cpu" else "local GPU")
    words.sort(key=lambda w: w["page"])
    for i, w in enumerate(words):
        w["index"] = i
    return words


def _text_layer_pages(pdf_path: str) -> set[int]:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return {p for p, page in enumerate(doc) if len(page.get_text("words")) >= 5}


def _ocr_auto(pdf_path: str, pages: list[PageInfo]) -> list[Word]:
    typed = _text_layer_pages(pdf_path)
    scanned = {p["page_index"] for p in pages} - typed
    words = _ocr_pymupdf(pdf_path, pages, typed) + (_ocr_local(pdf_path, pages, scanned) if scanned else [])
    words.sort(key=lambda w: w["page"])  # stable: keeps reading order within a page
    for i, w in enumerate(words):
        w["index"] = i
    return words


PROVIDERS = {"auto": _ocr_auto, "local": _ocr_local, "pymupdf": _ocr_pymupdf}


@traced("ingest_and_ocr")
def ingest_and_ocr(state: GraderState) -> dict:
    pdf_path = state["pdf_path"]
    if not Path(pdf_path).exists():
        raise FileNotFoundError(pdf_path)

    pages = _render_pages(pdf_path, state["job_id"])
    words = PROVIDERS[settings.ocr_provider](pdf_path, pages)
    emit({"type": "log", "message": f"OCR ({settings.ocr_provider}): {len(pages)} pages, {len(words)} words"})
    return {"pages": pages, "words": words}
