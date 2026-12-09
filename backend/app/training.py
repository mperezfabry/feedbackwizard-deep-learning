"""Server side of handwriting training: store a student's sample, run training, keep live status.

Training runs on the laptop GPU worker when one is set up (task kind "train": the worker downloads
the sample pages, trains, uploads the adapter as a zip, then posts the metrics), otherwise in a
background thread here. Status (queued / training / done / error + a live log) is kept in memory
for the Handwriting page; the trained model itself is on disk (app/handwriting.py storage).
"""

from __future__ import annotations

import io
import json
import shutil
import threading
import time
import zipfile
from pathlib import Path

from app import handwriting, worker_queue
from app.config import settings

STATUS: dict[str, dict] = {}            # student_id → {"state", "log": [...], "started", "metrics"?, "error"?}
UPLOADS: dict[str, bytes] = {}          # worker task id → adapter zip, until the training thread collects it
_lock = threading.Lock()


def sample_dir(sid: str) -> Path:
    return handwriting.student_dir(sid) / "sample"


def sample_pages(sid: str) -> list[Path]:
    d = sample_dir(sid)
    return sorted(d.glob("*.png"), key=lambda p: int(p.stem)) if d.is_dir() else []


def save_sample(sid: str, pdf_path: Path) -> int:
    """Render the uploaded sample (PDF, possibly made from phone photos) to page PNGs, upright."""
    import pymupdf

    from app import ocr_local

    d = sample_dir(sid)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            path = d / f"{i}.png"
            page.get_pixmap(dpi=settings.render_dpi).save(path)
            ocr_local.upright({"page_index": i, "image_path": str(path), "image_url": ""})
    return len(sample_pages(sid))


def status(sid: str) -> dict:
    with _lock:
        st = dict(STATUS.get(sid) or {})
    return {"training": st or None, "model": handwriting.model_info(sid), "sample_pages": len(sample_pages(sid))}


def start(sid: str, name: str = "") -> dict:
    pages = sample_pages(sid)
    if not pages:
        raise ValueError("upload the handwriting sample first")
    with _lock:
        cur = STATUS.get(sid)
        if cur and cur["state"] in ("queued", "training"):
            raise ValueError("already training")
        STATUS[sid] = {"state": "queued", "log": [], "started": time.time(), "name": name}
    threading.Thread(target=_run, args=(sid, pages), daemon=True).start()
    return status(sid)


def _log(sid: str, message: str, state: str | None = None) -> None:
    with _lock:
        st = STATUS[sid]
        st["log"].append({"t": time.time(), "message": message})
        if state:
            st["state"] = state


def _run(sid: str, pages: list[Path]) -> None:
    version = time.strftime("%Y%m%d-%H%M%S")
    out = handwriting.adapter_path(sid, version)
    try:
        if settings.worker_token:
            urls = [f"{settings.public_base_url}/handwriting/{sid}/sample/{p.name}" for p in pages]
            tid = worker_queue.submit(f"train-{sid}", {"kind": "train", "student_id": sid, "version": version,
                                                       "image_urls": urls, "timeout": 900})
            _log(sid, "queued for the GPU worker" + ("" if worker_queue.online() else " (offline — it will start "
                                                     "when the worker connects)"))
            first = True

            def progress(msg: str) -> None:
                nonlocal first
                _log(sid, msg, "training" if first else None)
                first = False

            result = worker_queue.wait(tid, on_progress=progress)
            if result.get("error"):
                raise RuntimeError(result["error"])
            blob = UPLOADS.pop(tid, None)
            if blob is None:
                raise RuntimeError("the worker finished but its model upload never arrived")
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                z.extractall(out)
            metrics = result["metrics"]
        else:
            _log(sid, "training here (no GPU worker configured)", "training")
            metrics = handwriting.train(sid, [str(p) for p in pages], out, log=lambda m: _log(sid, m))
        info = {"student_id": sid, "version": version, "trained": time.time(), "metrics": metrics}
        (handwriting.student_dir(sid) / "model.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        for old in (handwriting.student_dir(sid) / "models").iterdir():      # keep only the current model
            if old.name != version:
                shutil.rmtree(old, ignore_errors=True)
        with _lock:
            STATUS[sid].update(state="done", metrics=metrics)
        _log(sid, "model saved — papers by this student are now read with it")
    except Exception as e:  # surface it on the page
        shutil.rmtree(out, ignore_errors=True)
        with _lock:
            STATUS[sid].update(state="error", error=f"{type(e).__name__}: {e}")
        _log(sid, f"failed: {type(e).__name__}: {e}")


def delete_model(sid: str) -> None:
    d = handwriting.student_dir(sid)
    (d / "model.json").unlink(missing_ok=True)
    shutil.rmtree(d / "models", ignore_errors=True)
    with _lock:
        STATUS.pop(sid, None)


def adapter_zip(sid: str, version: str) -> bytes:
    path = handwriting.adapter_path(sid, version)
    if not path.is_dir():
        raise FileNotFoundError(version)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in path.iterdir():
            if f.is_file():
                z.write(f, f.name)
    return buf.getvalue()
