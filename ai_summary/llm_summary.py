"""
ai_summary/llm_summary.py

Integrates OpenAI GPT-4o-mini to generate natural language scene descriptions
from structured detection snapshots. Includes rate limiting, caching of the
last result, and graceful fallback on API failure.
"""

from __future__ import annotations

import time
from typing import Optional

from utils.logger import setup_logger

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL: str = "gpt-4o-mini"
MIN_CALL_INTERVAL: float = 8.0  # Minimum seconds between API calls

SYSTEM_PROMPT: str = (
    "You are an AI security camera assistant. You will be given a structured "
    "snapshot of what a camera is currently observing in a room. Your job is "
    "to generate a single, concise, natural language sentence (max 2 sentences) "
    "that describes what is happening. Be factual. Do not speculate. Use plain "
    "English suitable for a security log."
)

USER_PROMPT_TEMPLATE: str = (
    "Current scene: {person_count} people detected. "
    "Objects visible: {object_list}. "
    "Recent events: {events}. "
    "Describe what is happening."
)

logger = setup_logger("llm_summary")


class LLMSummary:
    """Generates AI scene descriptions using OpenAI GPT-4o-mini.

    Calls are rate-limited to at most one per :attr:`MIN_CALL_INTERVAL` seconds.
    Between calls the last cached description is returned.

    Attributes:
        model: OpenAI model identifier string.
    """

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL) -> None:
        """Initialise the OpenAI client.

        Args:
            api_key: OpenAI API key.
            model: Model identifier to use for completions.

        Raises:
            ImportError: If the ``openai`` package is not installed.
        """
        try:
            from openai import OpenAI  # noqa: PLC0415 — lazy import
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'openai' package is required for LLM summaries. "
                "Install it with: pip install openai"
            ) from exc

        self.model = model
        self._client = OpenAI(api_key=api_key)
        self._last_call_time: float = 0.0
        self._cached_summary: Optional[str] = None

        logger.info("LLMSummary initialised (model=%s, interval=%.0fs).", model, MIN_CALL_INTERVAL)

    # ── Public interface ───────────────────────────────────────────────────────

    def generate(self, snapshot: dict, recent_events: list[str]) -> Optional[str]:
        """Generate (or return cached) AI scene description.

        If the rate-limit interval has not elapsed, returns the cached result
        from the last successful call. On API failure, logs the error and
        returns ``None`` so the caller can fall back to the rule engine.

        Args:
            snapshot: Structured scene state dict from
                :meth:`~detection.tracker.SceneTracker.get_scene_snapshot`.
            recent_events: List of recent event name strings.

        Returns:
            A plain-text scene description, or ``None`` on failure.
        """
        now = time.monotonic()
        if (now - self._last_call_time) < MIN_CALL_INTERVAL:
            logger.debug("LLM rate-limit active — returning cached summary.")
            return self._cached_summary

        # Build user prompt
        person_count: int = snapshot.get("person_count", 0)
        objects: list[str] = snapshot.get("object_list", [])
        object_str = ", ".join(objects) if objects else "none"
        events_str = ", ".join(recent_events) if recent_events else "none"

        user_message = USER_PROMPT_TEMPLATE.format(
            person_count=person_count,
            object_list=object_str,
            events=events_str,
        )

        logger.debug("Calling OpenAI API — prompt: %s", user_message)

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=120,
                temperature=0.3,
            )
            description = response.choices[0].message.content.strip()
            self._cached_summary = description
            self._last_call_time = now
            logger.debug("LLM summary: %s", description)
            return description

        except Exception as exc:
            logger.error(
                "OpenAI API call failed: %s", exc, exc_info=True
            )
            return None
