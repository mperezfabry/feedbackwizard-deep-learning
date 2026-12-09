"""Node 7 — write a flat CSV ready for gradebook import."""

from __future__ import annotations

import csv

from app.config import settings
from app.nodes.common import emit, traced
from app.state import GraderState

COLUMNS = ["period", "student_id", "student_name", "assignment_id", "score", "max_score", "percent", "feedback"]


@traced("export_csv")
def export_csv(state: GraderState) -> dict:
    out = settings.jobs_dir / state["job_id"] / "grades.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for row in state.get("results", []):
            writer.writerow({k: row.get(k, "") for k in COLUMNS})
    url = f"{settings.public_base_url}/files/{state['job_id']}/grades.csv"
    emit({"type": "done", "csv_url": url, "count": len(state.get("results", []))})
    return {"csv_path": str(out)}
