"""The one place that talks to Claude. Returns parsed JSON, or None on any failure (callers fall back).

Used by generate_feedback (always) and verify_ocr (only when local OCR of a paper is unreadable).
Structured outputs guarantee the JSON shape; `fallbacks="default"` lets the API re-route to another
model if the primary one declines, so a batch doesn't stall.
"""

from __future__ import annotations

import functools
import json

from app.config import settings


@functools.lru_cache(maxsize=4)
def _client(api_key: str):
    import anthropic

    return anthropic.Anthropic(api_key=api_key)


def check_key(api_key: str) -> tuple[bool, str]:
    """Is this key accepted? Uses the free Models endpoint (no tokens billed)."""
    import anthropic

    try:
        next(iter(_client(api_key).models.list(limit=1)), None)
        return True, "Key accepted by Anthropic."
    except anthropic.AuthenticationError:
        return False, "Anthropic rejected this key."
    except anthropic.PermissionDeniedError:
        return False, "This key isn't allowed to use the API (check its workspace/permissions)."
    except anthropic.APIConnectionError as e:
        return False, f"Couldn't reach Anthropic ({e})."
    except anthropic.APIStatusError as e:
        return False, f"Anthropic returned {e.status_code}."


def claude_json(*, system: str, content: list[dict] | str, schema: dict, purpose: str,
                model: str | None = None, effort: str = "low", max_tokens: int = 2000) -> dict | None:
    import anthropic

    from app.nodes.common import emit  # local import: app.nodes imports this module

    def warn(msg: str) -> None:
        emit({"type": "log", "level": "warn", "message": f"{purpose}: {msg}"})

    from app import profile

    key = profile.api_key()
    if not key:  # bring-your-own-key: no key on the profile → no Claude calls at all
        warn("no Claude API key on your profile (Profile page)")
        return None
    try:
        resp = _client(key).beta.messages.create(
            model=model or settings.anthropic_model,
            max_tokens=max_tokens,
            system=system,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.AuthenticationError:
        warn("Anthropic rejected the API key on your profile")
        return None
    except anthropic.RateLimitError as e:
        warn(f"rate limited ({e})")
        return None
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        warn(f"API error ({e})")
        return None
    except anthropic.AnthropicError as e:
        warn(f"Claude client not configured ({e})")
        return None

    if resp.stop_reason in ("refusal", "max_tokens"):
        warn(f"stop_reason={resp.stop_reason}")
        return None
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        warn("response was not valid JSON")
        return None
