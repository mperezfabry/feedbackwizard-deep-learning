"""FastAPI server: upload → run graph in background → stream events over SSE → HITL resume.

    POST   /jobs                     multipart: one PDF, or several phone photos (`files`), and
                                     `step_mode` ("1" = pause before every node for approval) → {job_id}
    GET    /jobs                     recent jobs
    DELETE /jobs                     clear every job (files + state)
    DELETE /jobs/{id}                clear one job
    GET    /jobs/{id}                job status + pending interrupt / pause
    GET    /jobs/{id}/events         SSE stream (supports Last-Event-ID replay)
    POST   /jobs/{id}/resume         {"value": {...}} answers the pending HITL interrupt
    POST   /jobs/{id}/step           {"run_to_end": false} approve the next node (step mode)
    GET    /jobs/{id}/ocr            page images + every OCR word/box (side-by-side OCR view)
    POST   /jobs/{id}/regrade        re-run the same scans with the current profile settings → {job_id}
    GET    /profile                  grading sliders (+ the scoring thresholds they produce) + API-key status
    PUT    /profile/grading          {"harshness": 0..100, "creativity": 0..100}
    PUT    /profile/api-key          {"key": "sk-ant-..."} — verified with Anthropic, then saved (never returned)
    POST   /profile/api-key/test     re-check the saved key
    DELETE /profile/api-key          forget the key
    GET    /course                   what each course file was recognized as + roster + assignments
    POST   /course/files             upload gradebook / rubric / answer key / standards files
    DELETE /course/files/{path}      remove one
    GET    /files/{id}/...           rendered page PNGs, grades.csv, redacted copies
    GET    /gradebook                the built-in gradebook (students, assignments, scores, rubric files)
    GET    /gradebook.csv            download it
    POST   /gradebook/assignments    {title, kind, points, rubric, answer_key, prompt}
    PUT    /gradebook/assignments/{id}   same fields, partial
    DELETE /gradebook/assignments/{id}
    POST   /gradebook/students       {name, period, id?}
    DELETE /gradebook/students/{id}
    PUT    /gradebook/grades         {student_id, assignment_id, score|null}
    PUT    /profile/processing       {"when_gpu_offline": "wait"|"cpu"}
    GET    /handwriting              the script to hand-write + every student's model / training status
    POST   /handwriting/{sid}/sample multipart: the scanned sample (one PDF, or photos of the pages)
    GET    /handwriting/{sid}/sample/{n}.png   a sample page
    POST   /handwriting/{sid}/train  train (or retrain) that student's handwriting model
    GET    /handwriting/{sid}        status: sample pages, live training log, current model + metrics
    DELETE /handwriting/{sid}/model  forget the model (papers go back to the generic reader)
    GET    /worker/adapter/{sid}/{v} (worker) a student's model as a zip
    POST   /worker/progress/{task}   (worker) {"message"} while working
    POST   /worker/upload/{task}     (worker) multipart "file": a trained model zip
    GET    /worker/status            is the laptop GPU worker connected?
    GET    /worker/next?wait=25      (worker, X-Worker-Token) long-poll for a page to read → task | 204
    POST   /worker/result/{task}     (worker, X-Worker-Token) {"tilt", "words", ...} or {"error"}

Event payloads (the `data:` of each SSE message) are JSON objects with a `type`:
    job | page | node | annotation | submission | current | interrupt | paused | result | log | done | error
They are mirrored in frontend/lib/types.ts — keep both in sync.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

from app import course, gradebook, handwriting, profile, training, worker_queue
from app.config import settings
from app.graph import checkpointer, graph

app = FastAPI(title="FeedbackWizard")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
settings.jobs_dir.mkdir(parents=True, exist_ok=True)
settings.course_dir.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=settings.jobs_dir), name="files")

NODES = [n for n in graph.nodes if not n.startswith("__")]
COURSE_EXT = {".xlsx", ".ods", ".csv", ".txt", ".pdf"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


# --------------------------------------------------------------------------- #
# In-memory job registry (single process; jobs are lost on restart, their files are not)
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    id: str
    filename: str = ""
    step_mode: bool = False
    created: float = field(default_factory=time.time)
    status: str = "running"            # running | waiting | paused | done | error | cancelled
    pages: int = 0
    events: list[dict] = field(default_factory=list)
    pending_interrupt: dict | None = None
    paused: dict | None = None         # {"next": [...], "submission_id": ...} in step mode
    cancelled: bool = False
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def push(self, event: dict) -> None:
        async with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    def summary(self) -> dict:
        return {"job_id": self.id, "filename": self.filename, "created": self.created, "status": self.status,
                "step_mode": self.step_mode, "pages": self.pages}


JOBS: dict[str, Job] = {}


def _cfg(job_id: str) -> dict:
    return {"configurable": {"thread_id": job_id}}


async def _run(job: Job, graph_input: Any) -> None:
    """Run (or resume) the graph in a worker thread, forwarding stream chunks to the job."""
    loop = asyncio.get_running_loop()

    def forward(event: dict) -> None:
        asyncio.run_coroutine_threadsafe(job.push(event), loop).result()

    def run_sync() -> None:
        kw = {"interrupt_before": NODES} if job.step_mode else {}
        for mode, chunk in graph.stream(graph_input, _cfg(job.id), stream_mode=["updates", "custom"], **kw):
            if job.cancelled:
                return
            if mode == "custom":
                forward(chunk)
            elif mode == "updates" and chunk.get("__interrupt__"):   # HITL interrupt() (breakpoints are empty)
                intr = chunk["__interrupt__"][0]
                job.pending_interrupt = {"interrupt_id": intr.id, "payload": intr.value}
                job.status = "waiting"
                forward({"type": "interrupt", **job.pending_interrupt})
        if job.cancelled or job.pending_interrupt:
            return
        snap = graph.get_state(_cfg(job.id))
        if snap.next:  # stopped at a step-mode breakpoint
            job.status = "paused"
            job.paused = {"next": list(snap.next), "submission_id": snap.values.get("current_id")}
            forward({"type": "paused", **job.paused})

    job.status, job.pending_interrupt, job.paused = "running", None, None
    try:
        await asyncio.to_thread(run_sync)
        if job.status == "running" and not job.cancelled:
            job.status = "done"
    except Exception as e:  # surface failures to the UI instead of dying silently
        job.status = "error"
        await job.push({"type": "error", "message": f"{type(e).__name__}: {e}"})


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
@app.post("/jobs")
async def create_job(files: list[UploadFile] = File(...), step_mode: str = Form("0")) -> dict:
    names = [(f.filename or "").lower() for f in files]
    pdfs = [f for f, n in zip(files, names) if n.endswith(".pdf")]
    photos = [f for f, n in zip(files, names) if Path(n).suffix in IMAGE_EXT or (f.content_type or "").startswith("image/")]
    if not pdfs and not photos:
        raise HTTPException(400, "Upload a PDF or photos of the pages")
    if pdfs and (len(pdfs) > 1 or photos):
        raise HTTPException(400, "Upload either one PDF or a set of photos, not both")

    job_id = _new_job_id()
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True)
    pdf_path = job_dir / "input.pdf"
    job = JOBS[job_id] = Job(job_id, step_mode=step_mode in ("1", "true", "on"))

    if pdfs:
        pdf_path.write_bytes(await pdfs[0].read())
        job.filename = pdfs[0].filename or "upload.pdf"
    else:
        from app.scan import images_to_pdf

        info = await asyncio.to_thread(images_to_pdf, [await f.read() for f in photos], pdf_path)
        job.filename = f"{len(photos)} photo(s)"
        await job.push({"type": "log", "message": f"{info['pages']} photos → PDF; page edges found and "
                                                  f"straightened on {info['flattened']}"})
    import pymupdf

    with pymupdf.open(pdf_path) as d:
        job.pages = d.page_count

    await job.push({"type": "job", "job_id": job_id, "filename": job.filename, "step_mode": job.step_mode})
    if job.step_mode:
        await job.push({"type": "log", "message": "Step mode: the run pauses before every node — press Approve to continue"})
    _start(job, pdf_path)
    return {"job_id": job_id}


def _start(job: Job, pdf_path: Path) -> None:
    g = profile.grading()  # snapshot: moving the sliders mid-run doesn't change this run
    asyncio.create_task(job.push({"type": "log", "message": f"Settings: harshness {g['harshness']}, creativity {g['creativity']}"}))
    asyncio.create_task(_run(job, {"job_id": job.id, "pdf_path": str(pdf_path), "course_dir": str(settings.course_dir),
                                   "grading": g}))


def _new_job_id() -> str:
    return time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


GRADE_FIELDS = ("mcq", "spelling", "corrected_text", "essay", "score", "max_score", "feedback", "feedback_parts")


def _finished_state(job_id: str) -> dict | None:
    """The old run's graph state, if it's still in memory and got past the name split."""
    try:
        values = graph.get_state(_cfg(job_id)).values
    except Exception:
        return None
    return values if values.get("queue") and values.get("words") else None


@app.post("/jobs/{job_id}/regrade")
async def regrade(job_id: str, step_mode: bool | None = None) -> dict:
    """Grade the same papers again with the current Profile settings.

    Reuses the old run's pages, OCR words (including any Claude transcriptions), students and
    assignments, so only spelling → scoring → feedback run again. If the old run is no longer in
    memory (server restarted), it falls back to reading the scans again."""
    src = settings.jobs_dir / job_id / "input.pdf"
    if not src.exists():
        _404()
    old = JOBS.get(job_id)
    new_id = _new_job_id()
    new_dir = settings.jobs_dir / new_id
    new_dir.mkdir(parents=True)
    pdf_path = new_dir / "input.pdf"
    shutil.copyfile(src, pdf_path)
    job = JOBS[new_id] = Job(new_id, filename=f"re-grade of {old.filename if old else job_id}",
                             step_mode=old.step_mode if step_mode is None and old else bool(step_mode),
                             pages=old.pages if old else 0)
    await job.push({"type": "job", "job_id": new_id, "filename": job.filename, "step_mode": job.step_mode})

    prev = _finished_state(job_id)
    if prev is None:
        await job.push({"type": "log", "level": "warn", "message": "The earlier run isn't in memory any more "
                        "(server restarted) — reading the scans again"})
        _start(job, pdf_path)
        return {"job_id": new_id}

    for sub in ("pages", "redacted"):
        if (settings.jobs_dir / job_id / sub).is_dir():
            shutil.copytree(settings.jobs_dir / job_id / sub, new_dir / sub)
    move = lambda u: u.replace(f"/files/{job_id}/", f"/files/{new_id}/") if isinstance(u, str) else u
    pages = [{**p, "image_path": str(new_dir / "pages" / Path(p["image_path"]).name), "image_url": move(p["image_url"])}
             for p in prev["pages"]]
    subs = {sid: {**{k: v for k, v in s.items() if k not in GRADE_FIELDS},
                  **({"redacted_pdf_url": move(s["redacted_pdf_url"])} if s.get("redacted_pdf_url") else {})}
            for sid, s in prev["submissions"].items()}
    names = [a for a in prev.get("annotations", []) if a.get("kind") == "name_field"]
    g = profile.grading()
    values = {"job_id": new_id, "pdf_path": str(pdf_path), "course_dir": prev.get("course_dir", str(settings.course_dir)),
              "grading": g, "regrade": True, "pages": pages, "words": prev["words"], "submissions": subs,
              "queue": prev["queue"], "current_id": prev["queue"][0], "annotations": names}
    # Resume as if the name split had just finished → each paper: personal_ocr (applies a handwriting
    # model trained since the first run), then verify/classify skip (re-grade), then grading.
    await asyncio.to_thread(graph.update_state, _cfg(new_id), values, "split_and_identify")
    for p in pages:
        await job.push({"type": "page", "page": p})
    for a in names:
        await job.push({"type": "annotation", "annotation": a})
    for s in subs.values():
        await job.push({"type": "submission", "submission": s})
    await job.push({"type": "current", "submission_id": prev["queue"][0]})
    await job.push({"type": "log", "message": f"Re-grading {len(subs)} paper(s) with harshness {g['harshness']}, "
                                              f"creativity {g['creativity']} — OCR, names and assignments reused"})
    asyncio.create_task(_run(job, None))
    return {"job_id": new_id}


@app.get("/jobs")
async def list_jobs() -> list[dict]:
    return [j.summary() for j in sorted(JOBS.values(), key=lambda j: -j.created)]


def _delete(job_id: str) -> None:
    job = JOBS.pop(job_id, None)
    if job:
        job.cancelled = True
        job.status = "cancelled"
    worker_queue.cancel_job(job_id)             # unblocks a run waiting on the GPU worker
    try:
        checkpointer.delete_thread(job_id)
    except Exception:
        pass
    shutil.rmtree(settings.jobs_dir / job_id, ignore_errors=True)


@app.delete("/jobs")
async def clear_jobs() -> dict:
    ids = set(JOBS) | {p.name for p in settings.jobs_dir.iterdir() if p.is_dir()}
    for i in ids:
        _delete(i)
    return {"deleted": len(ids)}


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str) -> dict:
    if job_id not in JOBS and not (settings.jobs_dir / job_id).is_dir():
        _404()
    _delete(job_id)
    return {"deleted": 1}


@app.get("/jobs/{job_id}")
async def job_status(job_id: str) -> dict:
    job = JOBS.get(job_id) or _404()
    return {**job.summary(), "pending_interrupt": job.pending_interrupt, "paused": job.paused, "events": len(job.events)}


class ResumeBody(BaseModel):
    value: dict[str, Any]


@app.post("/jobs/{job_id}/resume")
async def resume(job_id: str, body: ResumeBody) -> dict:
    job = JOBS.get(job_id) or _404()
    if job.status != "waiting":
        raise HTTPException(409, f"Job is {job.status}, not waiting for input")
    kind = (job.pending_interrupt or {}).get("payload", {}).get("kind")
    expected = {"identify_student": ("student_id", "new_student", "student_name"),
                "classify_assignment": ("assignment_id", "new_assignment")}.get(kind, ())
    if expected and not any(k in body.value for k in expected):
        raise HTTPException(400, f"This question ({kind}) needs one of: {', '.join(expected)}")
    if isinstance(new := body.value.get("new_assignment"), dict):
        try:
            gradebook.check_new(new.get("title"), {k: v for k, v in new.items() if k != "title"})
        except ValueError as e:
            raise HTTPException(400, str(e))
    if isinstance(new := body.value.get("new_student"), dict) and not str(new.get("name", "")).strip():
        raise HTTPException(400, "name is required")
    await job.push({"type": "log", "message": f"Teacher answered: {json.dumps(body.value)}"})
    asyncio.create_task(_run(job, Command(resume=body.value)))
    return {"ok": True}


class StepBody(BaseModel):
    run_to_end: bool = False


@app.post("/jobs/{job_id}/step")
async def step(job_id: str, body: StepBody) -> dict:
    job = JOBS.get(job_id) or _404()
    if job.status != "paused":
        raise HTTPException(409, f"Job is {job.status}, not paused")
    if body.run_to_end:
        job.step_mode = False
        await job.push({"type": "log", "message": "Step mode off — running to the end"})
    else:
        await job.push({"type": "log", "message": f"Approved → {', '.join(job.paused['next'])}"})
    asyncio.create_task(_run(job, None))
    return {"ok": True}


@app.get("/jobs/{job_id}/ocr")
async def ocr(job_id: str) -> dict:
    if job_id not in JOBS:
        _404()
    v = graph.get_state(_cfg(job_id)).values
    subs = v.get("submissions", {})
    return {
        "pages": v.get("pages", []),
        "words": v.get("words", []),
        "submissions": [{k: s.get(k) for k in ("submission_id", "pages", "student_name", "raw_name", "ocr_source",
                                                "ocr_quality", "redacted_pdf_url", "ocr_personal")} for s in subs.values()],
    }


@app.get("/jobs/{job_id}/events")
async def events(job_id: str, last_event_id: str | None = Header(default=None)) -> StreamingResponse:
    job = JOBS.get(job_id) or _404()
    start = int(last_event_id) + 1 if last_event_id and last_event_id.isdigit() else 0

    async def gen():
        i = start
        while True:
            batch: list[dict] = []
            async with job.cond:
                if i >= len(job.events):
                    if job.status in ("done", "error", "cancelled"):
                        return
                    try:
                        await asyncio.wait_for(job.cond.wait(), timeout=15)
                    except asyncio.TimeoutError:
                        pass
                batch = job.events[i:]
            if not batch:
                yield ": keep-alive\n\n"  # yield outside the lock
                continue
            for ev in batch:
                yield f"id: {i}\ndata: {json.dumps(ev, default=str)}\n\n"
                i += 1

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------- #
# Profile: grading sliders + bring-your-own Claude API key
# --------------------------------------------------------------------------- #
def _profile() -> dict:
    g = profile.grading()
    return {"grading": g, "thresholds": profile.thresholds(g), "tone": profile.tone(g), "api_key": profile.key_status(),
            "processing": profile.processing(), "worker": {**worker_queue.status(), "enabled": bool(settings.worker_token)}}


class ProcessingBody(BaseModel):
    when_gpu_offline: str


@app.put("/profile/processing")
async def put_processing(body: ProcessingBody) -> dict:
    try:
        profile.save_processing(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _profile()


# --------------------------------------------------------------------------- #
# Laptop GPU worker (pull model: the worker connects out to us; see app/worker_queue.py)
# --------------------------------------------------------------------------- #
def _check_worker(token: str | None) -> None:
    import hmac

    if not settings.worker_token:
        raise HTTPException(404, "GPU worker not enabled on this server (set WORKER_TOKEN)")
    if not token or not hmac.compare_digest(token, settings.worker_token):
        raise HTTPException(401, "Bad worker token")


@app.get("/worker/adapter/{sid}/{version}")
async def worker_adapter(sid: str, version: str, x_worker_token: str | None = Header(None)) -> Response:
    _check_worker(x_worker_token)
    try:
        blob = await asyncio.to_thread(training.adapter_zip, sid, version)
    except FileNotFoundError:
        raise HTTPException(404, "No such model")
    return Response(blob, media_type="application/zip")


class ProgressBody(BaseModel):
    message: str


@app.post("/worker/progress/{task_id}")
async def worker_progress(task_id: str, body: ProgressBody, x_worker_token: str | None = Header(None)) -> dict:
    _check_worker(x_worker_token)
    return {"accepted": worker_queue.progress(task_id, body.message[:500])}


@app.post("/worker/upload/{task_id}")
async def worker_upload(task_id: str, file: UploadFile = File(...), x_worker_token: str | None = Header(None)) -> dict:
    _check_worker(x_worker_token)
    training.UPLOADS[task_id] = await file.read()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Personal handwriting models (app/handwriting.py, app/training.py)
# --------------------------------------------------------------------------- #
def _student(sid: str) -> dict:
    s = next((s for s in course.students() if s["id"] == sid), None)
    if s is None:
        raise HTTPException(404, "No such student in the gradebook")
    return s


@app.get("/handwriting")
async def handwriting_overview() -> dict:
    models = await asyncio.to_thread(handwriting.all_models)
    return {"script": handwriting.SCRIPT, "script_version": handwriting.SCRIPT_VERSION,
            "students": [{**s, **training.status(s["id"]),
                          "model": models.get(s["id"])} for s in course.students()]}


@app.get("/handwriting/{sid}")
async def handwriting_status(sid: str) -> dict:
    return {**_student(sid), **training.status(sid)}


@app.post("/handwriting/{sid}/sample")
async def handwriting_sample(sid: str, files: list[UploadFile] = File(...)) -> dict:
    _student(sid)
    names = [(f.filename or "").lower() for f in files]
    pdfs = [f for f, n in zip(files, names) if n.endswith(".pdf")]
    photos = [f for f, n in zip(files, names) if Path(n).suffix in IMAGE_EXT or (f.content_type or "").startswith("image/")]
    if not pdfs and not photos:
        raise HTTPException(400, "Upload a PDF or photos of the sample pages")
    tmp = handwriting.student_dir(sid) / "upload.pdf"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if pdfs:
        tmp.write_bytes(await pdfs[0].read())
    else:
        from app.scan import images_to_pdf

        await asyncio.to_thread(images_to_pdf, [await f.read() for f in photos], tmp)
    n = await asyncio.to_thread(training.save_sample, sid, tmp)
    tmp.unlink(missing_ok=True)
    return {"pages": n}


@app.get("/handwriting/{sid}/sample/{name}")
async def handwriting_sample_page(sid: str, name: str) -> FileResponse:
    p = training.sample_dir(sid) / Path(name).name
    if not p.is_file():
        raise HTTPException(404, "No such page")
    return FileResponse(p, media_type="image/png")


@app.post("/handwriting/{sid}/train")
async def handwriting_train(sid: str) -> dict:
    s = _student(sid)
    try:
        return training.start(sid, s["name"])
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/handwriting/{sid}/model")
async def handwriting_delete(sid: str) -> dict:
    training.delete_model(sid)
    return {"deleted": sid}


@app.get("/worker/status")
async def worker_status() -> dict:
    return {**worker_queue.status(), "enabled": bool(settings.worker_token)}


@app.get("/worker/next")
async def worker_next(wait: float = 25.0, name: str = "worker", device: str = "",
                      x_worker_token: str | None = Header(None)):
    from fastapi.responses import Response

    _check_worker(x_worker_token)
    worker_queue.heartbeat(name[:40], device[:40])
    task = await asyncio.to_thread(worker_queue.claim, max(0.0, min(wait, 30.0)))
    worker_queue.heartbeat(name[:40], device[:40])
    return task if task else Response(status_code=204)


@app.post("/worker/result/{task_id}")
async def worker_result(task_id: str, body: dict[str, Any], x_worker_token: str | None = Header(None)) -> dict:
    _check_worker(x_worker_token)
    return {"accepted": worker_queue.complete(task_id, body)}


@app.get("/profile")
async def get_profile() -> dict:
    return _profile()


class GradingBody(BaseModel):
    harshness: int | None = None
    creativity: int | None = None


@app.put("/profile/grading")
async def put_grading(body: GradingBody) -> dict:
    profile.save_grading(body.model_dump())
    return _profile()


class KeyBody(BaseModel):
    key: str


@app.put("/profile/api-key")
async def put_api_key(body: KeyBody) -> dict:
    from app.llm import check_key

    key = body.key.strip()
    if not key.startswith("sk-ant-") or len(key) < 30 or any(c.isspace() for c in key):
        raise HTTPException(400, "That doesn't look like an Anthropic API key (it starts with sk-ant-).")
    ok, msg = await asyncio.to_thread(check_key, key)
    if not ok:
        raise HTTPException(400, msg)
    profile.save_api_key(key)
    return {**_profile(), "message": msg}


@app.post("/profile/api-key/test")
async def test_api_key() -> dict:
    from app.llm import check_key

    key = profile.api_key()
    if not key:
        raise HTTPException(404, "No key saved")
    ok, msg = await asyncio.to_thread(check_key, key)
    return {"ok": ok, "message": msg}


@app.delete("/profile/api-key")
async def delete_api_key() -> dict:
    profile.delete_api_key()
    return _profile()


# --------------------------------------------------------------------------- #
# Course files (gradebook, rubrics, answer keys, standards)
# --------------------------------------------------------------------------- #
def _course_path(rel: str) -> Path:
    root = settings.course_dir.resolve()
    p = (root / rel).resolve()
    if root not in p.parents:
        raise HTTPException(400, "Bad path")
    return p


@app.get("/course")
async def get_course() -> dict:
    info = await asyncio.to_thread(course.describe)
    root = settings.course_dir
    known = {f["path"]: f["kind"] for f in info["files"]}
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in COURSE_EXT and not p.name.startswith((".", "~$")):
            rel = p.relative_to(root).as_posix()
            kind = known.get(rel) or {".pdf": "standards pdf", ".txt": "prompt"}.get(p.suffix.lower(), "unrecognized")
            files.append({"path": rel, "kind": kind, "size": p.stat().st_size, "modified": p.stat().st_mtime})
    return {**info, "files": files}


@app.post("/course/files")
async def upload_course_files(files: list[UploadFile] = File(...)) -> dict:
    saved = []
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in COURSE_EXT:
            raise HTTPException(400, f"{name}: use .xlsx, .ods, .csv, .txt or .pdf")
        dest = _course_path(name)
        dest.write_bytes(await f.read())
        saved.append(name)
    return {"saved": saved}


@app.delete("/course/files/{rel:path}")
async def delete_course_file(rel: str) -> dict:
    p = _course_path(rel)
    if not p.is_file():
        raise HTTPException(404, "No such file")
    p.unlink()
    return {"deleted": rel}


# --------------------------------------------------------------------------- #
# Built-in gradebook
# --------------------------------------------------------------------------- #
def _gradebook_view() -> dict:
    info = course.load()                       # also imports any new gradebook spreadsheet
    book = gradebook.load() or {"students": [], "assignments": [], "grades": {}, "imports": {}}
    resolved = {a["id"]: a for a in info["assignments"]} if info.get("source") != "examples" else {}
    assignments = []
    for a in book["assignments"]:
        r = resolved.get(a["id"], {})
        rub = r.get("rubric")
        assignments.append({**a, "type": r.get("type"), "questions": len(r.get("answer_key") or {}),
                            "rubric_criteria": [c["name"] for c in rub["criteria"]] if rub else [],
                            "has_prompt": bool(r.get("prompt"))})
    return {"students": book["students"], "assignments": assignments, "grades": book["grades"],
            "imports": book.get("imports", {}), "rubric_files": info.get("rubric_files", [])}


def _bad(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except KeyError as e:
        raise HTTPException(404, f"Unknown {e}")


@app.get("/gradebook")
async def get_gradebook() -> dict:
    return await asyncio.to_thread(_gradebook_view)


@app.get("/gradebook.csv")
async def gradebook_csv() -> PlainTextResponse:
    return PlainTextResponse(gradebook.to_csv(), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="gradebook.csv"'})


class AssignmentBody(BaseModel):
    title: str | None = None
    kind: str | None = None
    points: float | None = None
    rubric: str | None = None
    answer_key: str | None = None
    prompt: str | None = None


@app.post("/gradebook/assignments")
async def add_assignment(body: AssignmentBody) -> dict:
    fields = body.model_dump(exclude_unset=True)
    title = fields.pop("title", None) or ""
    return _bad(gradebook.add_assignment, None, title=title, **fields)


@app.put("/gradebook/assignments/{aid}")
async def update_assignment(aid: str, body: AssignmentBody) -> dict:
    return _bad(gradebook.update_assignment, None, aid, body.model_dump(exclude_unset=True))


@app.delete("/gradebook/assignments/{aid}")
async def delete_assignment(aid: str) -> dict:
    gradebook.delete_assignment(None, aid)
    return {"deleted": aid}


class StudentBody(BaseModel):
    name: str
    period: str = ""
    id: str | None = None


@app.post("/gradebook/students")
async def add_student(body: StudentBody) -> dict:
    return _bad(gradebook.add_student, None, name=body.name, period=body.period, sid=body.id)


@app.delete("/gradebook/students/{sid}")
async def delete_student(sid: str) -> dict:
    gradebook.delete_student(None, sid)
    return {"deleted": sid}


class GradeBody(BaseModel):
    student_id: str
    assignment_id: str
    score: float | None = None


@app.put("/gradebook/grades")
async def put_grade(body: GradeBody) -> dict:
    gradebook.set_grade(None, body.student_id, body.assignment_id, body.score)
    return {"ok": True}


def _warm_up() -> None:
    """Background: download/load models and index the standards so the first scan isn't slow."""
    import logging

    log = logging.getLogger("uvicorn.error")
    try:
        from app import ocr_local
        from app.nodes.rubric_or_rag_eval import _standards_index, embed

        log.info("warm-up: loading OCR models…")
        ocr_local.warm_up()
        embed(["warm up"])
        stds = course.standards()
        _standards_index(tuple(r.get("embed_text") or f'{r["id"]}: {r["text"]}' for r in stds))
        log.info("warm-up: done (%d standards indexed)", len(stds))
    except Exception as e:  # never take the server down over this
        log.warning("warm-up failed: %s", e)


if settings.warm_up:
    import threading

    threading.Thread(target=_warm_up, daemon=True).start()


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


def _404():
    raise HTTPException(404, "Unknown job")
