"""The teacher's profile: grading preferences + their own Claude API key (bring-your-own-key).

Layout (one folder per user, so more users can be added later):
    PROFILE_DIR/<user>/settings.json    {"harshness": 0..100, "creativity": 0..100}
    PROFILE_DIR/<user>/secrets.json     {"anthropic_api_key": "...", "updated": ts}   mode 0600

The API key is write-only from the outside: the API only ever returns a masked hint.
It's sent nowhere except to Anthropic, on this teacher's own requests.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from app.config import settings

DEFAULT_USER = "default"
DEFAULTS = {"harshness": 50, "creativity": 30}


def _dir(user: str = DEFAULT_USER) -> Path:
    d = settings.profile_dir / user
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_private(path: Path, data: dict) -> None:
    """Write with 0600 permissions from the first byte (no window where it's world-readable)."""
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- grading preferences
def grading(user: str = DEFAULT_USER) -> dict:
    s = {**DEFAULTS, **_read(_dir(user) / "settings.json")}
    return {k: int(s[k]) for k in DEFAULTS}


PROCESSING_DEFAULTS = {"when_gpu_offline": "wait"}      # "wait" for the laptop, or "cpu" (server, slow)


def processing(user: str = DEFAULT_USER) -> dict:
    s = _read(_dir(user) / "settings.json")
    v = s.get("when_gpu_offline", PROCESSING_DEFAULTS["when_gpu_offline"])
    return {"when_gpu_offline": v if v in ("wait", "cpu") else "wait"}


def save_processing(values: dict, user: str = DEFAULT_USER) -> dict:
    if values.get("when_gpu_offline") not in ("wait", "cpu"):
        raise ValueError("when_gpu_offline must be 'wait' or 'cpu'")
    s = _read(_dir(user) / "settings.json")
    s["when_gpu_offline"] = values["when_gpu_offline"]
    _write_private(_dir(user) / "settings.json", s)
    return processing(user)


def save_grading(values: dict, user: str = DEFAULT_USER) -> dict:
    cur = grading(user)
    for k in DEFAULTS:
        if k in values and values[k] is not None:
            cur[k] = max(0, min(100, int(values[k])))
    _write_private(_dir(user) / "settings.json", {**_read(_dir(user) / "settings.json"), **cur})
    return cur


def thresholds(g: dict | None) -> dict:
    """Harshness 0..100 → the deterministic scoring knobs (50 = the original calibration).

    sim_lo / sim_hi : embedding similarity mapped onto rubric levels 1..4 (higher = harder to earn a 4)
    thesis_ok       : similarity a thesis needs to the prompt to count as clear
    conv_rates      : spelling errors per 100 words allowed for conventions levels 4 / 3 / 2
    level_bias      : added to each criterion's raw 1..4 level before rounding (lenient +0.6 … harsh −0.6),
                      so borderline work tips up or down
    """
    h = (g or DEFAULTS).get("harshness", 50)
    s = (h - 50) / 50                                  # -1 lenient … +1 harsh
    f = 1 - 0.5 * s                                    # error-rate allowance: ×1.5 lenient … ×0.5 harsh
    return {
        "sim_lo": round(0.15 + 0.06 * s, 3),
        "sim_hi": round(0.60 + 0.08 * s, 3),
        "thesis_ok": round(0.45 + 0.07 * s, 3),
        "conv_rates": [round(1 * f, 2), round(3 * f, 2), round(6 * f, 2)],
        "level_bias": round(-0.6 * s, 2),
    }


def tone(g: dict | None) -> str:
    """Instructions for the feedback writer from harshness + creativity."""
    g = g or DEFAULTS
    h, c = g.get("harshness", 50), g.get("creativity", 30)
    if h < 25:
        t = "Be especially gentle and encouraging; lead with strengths and frame every gap as a next step."
    elif h < 60:
        t = "Be warm but honest; name the most important gap plainly."
    elif h < 85:
        t = "Be direct and exacting; hold the work to a high standard and name every significant weakness."
    else:
        t = "Be blunt and rigorous, as for an advanced course; do not soften criticism, but stay respectful."
    if c < 25:
        w = "Use plain, precise, factual wording. No figurative language."
    elif c < 70:
        w = "Use natural, varied wording."
    else:
        w = "Use vivid, engaging wording and a concrete analogy where it helps — but never invent facts about the work."
    return f"{t} {w}"


# --------------------------------------------------------------------------- API key
def api_key(user: str = DEFAULT_USER) -> str | None:
    return _read(_dir(user) / "secrets.json").get("anthropic_api_key") or None


def key_status(user: str = DEFAULT_USER) -> dict:
    s = _read(_dir(user) / "secrets.json")
    k = s.get("anthropic_api_key")
    return {"set": bool(k), "hint": f"{k[:7]}…{k[-4:]}" if k else None, "updated": s.get("updated")}


def save_api_key(key: str, user: str = DEFAULT_USER) -> dict:
    _write_private(_dir(user) / "secrets.json", {"anthropic_api_key": key.strip(), "updated": time.time()})
    return key_status(user)


def delete_api_key(user: str = DEFAULT_USER) -> None:
    (_dir(user) / "secrets.json").unlink(missing_ok=True)
