"""GPU worker: run on the laptop to read scanned pages for the FeedbackWizard server.

    cd backend
    .venv\\Scripts\\python -m app.worker            (or double-click start-gpu-worker.bat)

Needs WORKER_SERVER (the server's API, e.g. http://localhost:8000/api) and WORKER_TOKEN (same value as
the server's deploy/.env) in backend/.env. It connects OUT to the server over the tailnet and
long-polls for pages, so nothing on the laptop accepts incoming connections.

Tasks (see app/worker_queue.py):
  page   download the rendered page → turn it upright → docTR + TrOCR (+ answer-list reader) → words
  lines  re-read a paper's handwritten lines with the student's handwriting model (downloaded once
         and cached in data/worker-adapters/)
  train  download a student's handwriting sample → fine-tune their model (app/handwriting.py),
         posting progress → upload the model zip → metrics
Images are kept only in a temp folder while they're being used.
Stop with Ctrl+C; anything half-done is handed out again by the server after a few minutes.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin

import httpx

from app.config import settings

log = logging.getLogger("worker")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if not settings.worker_server or not settings.worker_token:
        sys.exit("Set WORKER_SERVER and WORKER_TOKEN in backend/.env (see backend/.env.example).")

    from app import ocr_local

    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no CUDA!)"
    log.info("loading models on %s …", device)
    ocr_local.warm_up()
    log.info("ready — waiting for pages from %s", settings.worker_server)

    api = settings.worker_server
    headers = {"X-Worker-Token": settings.worker_token}
    params = {"wait": 25, "name": settings.worker_name, "device": device}
    tmp = Path(tempfile.mkdtemp(prefix="fw-worker-"))
    done = 0
    with httpx.Client(headers=headers, timeout=httpx.Timeout(60.0, connect=10.0)) as http:
        while True:
            try:
                r = http.get(f"{api}/worker/next", params=params)
                if r.status_code == 204:
                    continue
                r.raise_for_status()
                task = r.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (401, 404):
                    sys.exit(f"Server refused the worker: {e.response.text}")
                log.warning("server error %s; retrying in 10 s", e.response.status_code)
                time.sleep(10)
                continue
            except httpx.HTTPError as e:
                log.warning("can't reach the server (%s); retrying in 10 s", type(e).__name__)
                time.sleep(10)
                continue

            t0 = time.time()
            kind = task.get("kind", "page")
            try:
                result = HANDLERS[kind](http, api, tmp, task)
            except Exception as e:  # report it; the server falls back (reads the page itself / shows the error)
                log.exception("%s task for %s failed", kind, task["job_id"])
                result = {"error": f"{type(e).__name__}: {e}"}
            try:
                http.post(f"{api}/worker/result/{task['id']}", json=result, timeout=120).raise_for_status()
            except httpx.HTTPError as e:
                log.warning("couldn't send the result (%s); the server will hand the task out again", e)
                continue
            done += 1
            log.info("%s %s: %s in %.1f s  (%d tasks so far)", kind, task["job_id"], _summary(kind, task, result),
                     time.time() - t0, done)


def _download(http, api: str, url: str, dest: Path) -> Path:
    dest.write_bytes(http.get(urljoin(api + "/", url.split("?")[0])).raise_for_status().content)   # "/api/…" or absolute
    return dest


def _page(http, api, tmp, task) -> dict:
    from app import ocr_local

    img = _download(http, api, task["image_url"], tmp / f"{task['id']}.png")
    try:
        return ocr_local.read_page({"page_index": task["page"], "image_path": str(img), "image_url": task["image_url"]})
    finally:
        img.unlink(missing_ok=True)


def _adapter(http, api, sid: str, version: str) -> Path:
    """A student's handwriting model, downloaded once and cached on the laptop."""
    import io
    import re
    import zipfile

    d = Path(settings.data_dir) / "worker-adapters" / re.sub(r"[^A-Za-z0-9_.-]", "_", sid) / version
    if not (d / "adapter_config.json").exists():
        blob = http.get(f"{api}/worker/adapter/{sid}/{version}", timeout=120).raise_for_status().content
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            z.extractall(d)
    return d


def _lines(http, api, tmp, task) -> dict:
    from app import handwriting

    path = _adapter(http, api, task["student_id"], task["version"])
    img = _download(http, api, task["image_url"], tmp / f"{task['id']}.png")
    try:
        return {"lines": handwriting.read_lines_personal(str(img), task["lines"], task["student_id"],
                                                         task["version"], path)}
    finally:
        img.unlink(missing_ok=True)


def _train(http, api, tmp, task) -> dict:
    import shutil
    import zipfile

    from app import handwriting

    work = tmp / task["id"]
    work.mkdir()
    try:
        pages = [str(_download(http, api, u, work / f"sample{i}.png")) for i, u in enumerate(task["image_urls"])]

        def progress(msg: str) -> None:
            log.info("train %s: %s", task["student_id"], msg)
            try:
                http.post(f"{api}/worker/progress/{task['id']}", json={"message": msg}, timeout=30)
            except httpx.HTTPError:
                pass

        out = work / "adapter"
        metrics = handwriting.train(task["student_id"], pages, out, log=progress)
        blob = work / "adapter.zip"
        with zipfile.ZipFile(blob, "w", zipfile.ZIP_DEFLATED) as z:
            for f in out.iterdir():
                z.write(f, f.name)
        progress(f"uploading the model ({blob.stat().st_size / 1e6:.1f} MB)")
        with blob.open("rb") as fh:
            http.post(f"{api}/worker/upload/{task['id']}", files={"file": ("adapter.zip", fh, "application/zip")},
                      timeout=300).raise_for_status()
        return {"metrics": metrics}
    finally:
        shutil.rmtree(work, ignore_errors=True)


HANDLERS = {"page": _page, "lines": _lines, "train": _train}


def _summary(kind: str, task: dict, r: dict) -> str:
    if r.get("error"):
        return "failed"
    if kind == "page":
        return f"page {task['page'] + 1}: {len(r.get('words', []))} words" + (f", turned {r['tilt']}°" if r.get("tilt") else "")
    if kind == "lines":
        return f"page {task['page'] + 1}: re-read {len(r['lines'])} lines for {task['student_id']}"
    m = r.get("metrics", {})
    return f"trained {task['student_id']}: held-out CER {m.get('before', {}).get('cer')} → {m.get('after', {}).get('cer')}"

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
