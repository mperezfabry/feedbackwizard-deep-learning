"""Server side of the GPU worker: a queue of "read this page" tasks that a worker pulls.

The heavy OCR models (orientation check, docTR, TrOCR, the answer-list reader) are slow on the home
server's CPU (~35 s/page) and fast on a laptop GPU (~2.6 s/page). The server stays the front door
(phone uploads, gradebook, pipeline, review); `python -m app.worker` on the laptop connects OUT to
it, long-polls GET /worker/next, reads the page image, and POSTs the words back. Nothing has to
accept inbound connections on the laptop.

Task kinds (the worker dispatches on "kind"):
  page   read a whole scanned page (orientation, docTR, TrOCR, answer lists)      → {"tilt", "words"}
  lines  re-read some handwritten lines with a student's handwriting model        → {"lines": {...}}
  train  train a student's handwriting model from their sample pages (minutes)    → metrics + adapter
A worker can post progress messages while it works (shown live for training).

Thread-safe: the graph runs in worker threads and blocks in `run()` until its pages come back.
"""

from __future__ import annotations

import threading
import time
import uuid

ONLINE_FOR = 45.0        # s since the worker's last poll for it to count as online
CLAIM_TIMEOUT = 180.0    # s a claimed page may take before it's handed out again

_cv = threading.Condition()
_tasks: dict[str, dict] = {}       # id → {id, job_id, page, image_url, state, claimed_at, result}
_queue: list[str] = []             # queued task ids, oldest first
_worker = {"name": "", "last_seen": 0.0, "device": ""}


class Cancelled(Exception):
    pass


def heartbeat(name: str, device: str = "") -> None:
    with _cv:
        _worker.update(name=name, device=device or _worker["device"], last_seen=time.time())


def online() -> bool:
    return time.time() - _worker["last_seen"] < ONLINE_FOR


def status() -> dict:
    with _cv:
        return {"online": online(), "name": _worker["name"], "device": _worker["device"],
                "last_seen": _worker["last_seen"] or None, "queued": len(_queue),
                "in_progress": sum(1 for t in _tasks.values() if t["state"] == "claimed")}


def claim(timeout: float) -> dict | None:
    """Worker side: wait up to `timeout` s for a page to read."""
    end = time.time() + timeout
    with _cv:
        while True:
            _requeue_stale()
            if _queue:
                t = _tasks[_queue.pop(0)]
                t.update(state="claimed", claimed_at=time.time())
                return {"id": t["id"], "job_id": t["job_id"], **t["payload"]}
            left = end - time.time()
            if left <= 0:
                return None
            _cv.wait(min(left, 5.0))


def complete(task_id: str, result: dict) -> bool:
    with _cv:
        t = _tasks.get(task_id)
        if not t or t["state"] in ("done", "cancelled"):
            return False
        t.update(state="done", result=result)
        _cv.notify_all()
        return True


def progress(task_id: str, message: str) -> bool:
    with _cv:
        t = _tasks.get(task_id)
        if not t or t["state"] != "claimed":
            return False
        t["progress"].append({"t": time.time(), "message": message})
        t["claimed_at"] = time.time()          # still alive
        _cv.notify_all()
        return True


def submit(job_id: str, payload: dict) -> str:
    """Queue one task (any kind); returns its id. See wait()."""
    tid = uuid.uuid4().hex
    with _cv:
        _tasks[tid] = {"id": tid, "job_id": job_id, "payload": payload, "state": "queued", "claimed_at": 0.0,
                       "result": None, "progress": []}
        _queue.append(tid)
        _cv.notify_all()
    return tid


def wait(tid: str, on_progress=None, poll: float = 2.0) -> dict:
    """Block until task `tid` is done; on_progress(message) for each progress post. Raises Cancelled."""
    seen = 0
    while True:
        with _cv:
            _requeue_stale()
            t = _tasks.get(tid)
            if t is None or t["state"] == "cancelled":
                raise Cancelled(tid)
            new, seen = t["progress"][seen:], len(t["progress"])
            if t["state"] == "done":
                _tasks.pop(tid, None)
        for p in new:
            if on_progress:
                on_progress(p["message"])
        if t["state"] == "done":
            return t["result"]
        with _cv:
            _cv.wait(poll)


def cancel_job(job_id: str) -> None:
    with _cv:
        for t in _tasks.values():
            if t["job_id"] == job_id and t["state"] != "done":
                t["state"] = "cancelled"
        _queue[:] = [i for i in _queue if _tasks[i]["state"] == "queued"]
        _cv.notify_all()


def _requeue_stale() -> None:
    now = time.time()
    for t in _tasks.values():
        if t["state"] == "claimed" and now - t["claimed_at"] > t["payload"].get("timeout", CLAIM_TIMEOUT):
            t["state"] = "queued"
            _queue.append(t["id"])


def run(job_id: str, pages: list[dict], *, give_up_when_offline: bool, on_result) -> list[int]:
    """Queue one task per page and block until each comes back, calling on_result(page_dict, result)
    in page order as results become available. Returns the page indexes NOT read by the worker
    (if `give_up_when_offline` and the worker disappears) so the caller can read them on the CPU.
    Raises Cancelled if the job is deleted meanwhile."""
    ids = []
    with _cv:
        for info in pages:
            tid = uuid.uuid4().hex
            payload = {"kind": "page", "page": info["page_index"], "image_url": info["image_url"], **info.get("task", {})}
            _tasks[tid] = {"id": tid, "job_id": job_id, "payload": payload, "state": "queued", "claimed_at": 0.0,
                           "result": None, "progress": []}
            _queue.append(tid)
            ids.append(tid)
        _cv.notify_all()
    pending = list(zip(ids, pages))
    try:
        while pending:
            with _cv:
                _requeue_stale()
                t = _tasks[pending[0][0]]
                if t["state"] == "cancelled":
                    raise Cancelled(job_id)
                if t["state"] != "done":
                    if give_up_when_offline and not online():
                        left = [info["page_index"] for tid, info in pending if _tasks[tid]["state"] != "done"]
                        for tid, _ in pending:
                            if _tasks[tid]["state"] == "queued":
                                _tasks[tid]["state"] = "cancelled"
                        _queue[:] = [i for i in _queue if _tasks[i]["state"] == "queued"]
                        done_now = [(tid, info) for tid, info in pending if _tasks[tid]["state"] == "done"]
                        for tid, info in done_now:
                            on_result(info, _tasks[tid]["result"])
                        return left
                    _cv.wait(2.0)
                    continue
            tid, info = pending.pop(0)
            on_result(info, t["result"])
        return []
    finally:
        with _cv:
            for tid in ids:
                _tasks.pop(tid, None)
