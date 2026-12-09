"""Runtime settings, read from environment variables (see backend/.env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional convenience
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

BACKEND_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("DATA_DIR") or BACKEND_DIR / "data")
    jobs_dir: Path = Path(os.getenv("JOBS_DIR") or BACKEND_DIR / "data" / "jobs")
    # Per-user preferences + their own Claude API key (app/profile.py). Keep out of git/backups you share.
    profile_dir: Path = Path(os.getenv("PROFILE_DIR") or BACKEND_DIR / "data" / "profile")
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000")
    cors_origins: list[str] = field(
        default_factory=lambda: (os.getenv("CORS_ORIGINS") or "http://localhost:3000,http://localhost:3001").split(",")
    )

    # OCR (all local — no page leaves the machine unless the Claude fallback below kicks in):
    #   "auto"    — pages with a text layer use it (typed/digital PDFs); scanned pages use "local"
    #   "local"   — docTR word boxes + TrOCR handwriting recognition (app/ocr_local.py)
    #   "pymupdf" — text layer only (typed/digital PDFs)
    ocr_provider: str = os.getenv("OCR_PROVIDER") or "auto"
    handwriting_model: str = os.getenv("HANDWRITING_MODEL") or "microsoft/trocr-base-handwritten"

    # Backup when local OCR of a paper is unreadable: send Claude a DE-IDENTIFIED copy
    # (name line blanked out) to transcribe. "claude" or "off".
    ocr_fallback: str = os.getenv("OCR_FALLBACK") or "off"
    ocr_fallback_min_conf: float = float(os.getenv("OCR_FALLBACK_MIN_CONF") or "0.80")   # mean word confidence
    ocr_fallback_max_weak: float = float(os.getenv("OCR_FALLBACK_MAX_WEAK") or "0.25")    # share of lines < 0.70 conf
    ocr_fallback_max_unknown: float = float(os.getenv("OCR_FALLBACK_MAX_UNKNOWN") or "0.30")  # share of non-words
    render_dpi: int = int(os.getenv("RENDER_DPI", "150"))

    # Human-in-the-loop thresholds
    name_match_threshold: float = float(os.getenv("NAME_MATCH_THRESHOLD", "85"))   # thefuzz 0..100
    classify_threshold: float = float(os.getenv("CLASSIFY_THRESHOLD", "0.60"))     # predict_proba

    # Spell check
    ocr_confidence_floor: float = float(os.getenv("OCR_CONFIDENCE_FLOOR", "0.80"))

    # Standards retrieval filters (comma lists, empty = all). Grades as printed: K,1..8,6-8,9-12.
    # Strands by name or code: "World History,American History" or "W,A".
    standards_grades: str = os.getenv("STANDARDS_GRADES", "")
    standards_strands: str = os.getenv("STANDARDS_STRANDS", "")

    # Essay scoring
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # LLM (generate_feedback; and verify_ocr's fallback). Claude 3.5 Sonnet is retired; this is its current successor.
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    ocr_fallback_model: str = os.getenv("OCR_FALLBACK_MODEL") or os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-5-5"
    # Set to "0" to skip the API and use a template (offline demos).
    use_llm: bool = os.getenv("USE_LLM", "0") == "1"

    # Load the OCR + embedding models in the background at startup (first scan isn't slow). Docker sets 1.
    warm_up: bool = (os.getenv("WARM_UP") or "0") == "1"
    # Laptop GPU worker (app/worker.py ↔ app/worker_queue.py). Server: set WORKER_TOKEN to enable the
    # queue. Laptop: the same WORKER_TOKEN plus WORKER_SERVER (the server's API base, e.g. http://localhost:8000).
    worker_token: str = os.getenv("WORKER_TOKEN") or ""
    worker_server: str = (os.getenv("WORKER_SERVER") or "").rstrip("/")
    worker_name: str = os.getenv("WORKER_NAME") or os.getenv("COMPUTERNAME") or os.getenv("HOSTNAME") or "worker"

    # Demo pacing: seconds to pause between streamed markups so the audience can follow.
    demo_markup_delay: float = float(os.getenv("DEMO_MARKUP_DELAY", "0.15"))

    # Folder holding the teacher's gradebook .xlsx, answer-key / rubric CSVs (see app/course.py).
    # Defaults to the project root, next to backend/ and frontend/.
    course_dir: Path = Path(os.getenv("COURSE_DIR") or BACKEND_DIR.parent)

    @property
    def example_roster_path(self) -> Path:
        return self.data_dir / "roster.example.json"

    @property
    def example_gradebook_path(self) -> Path:
        return self.data_dir / "gradebook.example.json"

    @property
    def example_standards_path(self) -> Path:
        return self.data_dir / "standards.example.json"


settings = Settings()
