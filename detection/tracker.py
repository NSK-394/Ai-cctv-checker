"""
detection/tracker.py

Maintains a rolling snapshot of detection history, tracks scene-level state
variables, and fires named events (with debouncing) when conditions change.
This is the core intelligence layer of the AI CCTV system.
"""

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from detection.detector import Detection

from utils.logger import setup_logger

# ── Constants ──────────────────────────────────────────────────────────────────
HISTORY_SIZE: int = 10          # Number of past detection snapshots to keep
DEBOUNCE_SECONDS: float = 5.0   # Minimum seconds between repeated event firings

# Event name constants
EVENT_PERSON_ENTERED: str = "PERSON_ENTERED"
EVENT_PERSON_LEFT: str = "PERSON_LEFT"
EVENT_ROOM_EMPTY: str = "ROOM_EMPTY"
EVENT_GROUP_ACTIVITY: str = "GROUP_ACTIVITY"
EVENT_PHONE_USAGE: str = "PHONE_USAGE_DETECTED"
EVENT_LAPTOP_USAGE: str = "LAPTOP_USAGE_DETECTED"
EVENT_ROOM_OCCUPIED: str = "ROOM_OCCUPIED"

GROUP_THRESHOLD: int = 3  # Person count at which GROUP_ACTIVITY is triggered

logger = setup_logger("tracker")


class SceneTracker:
    """Tracks scene state over time and emits debounced named events.

    Maintains a rolling history of detection lists and compares each new
    update against the previous state to detect transitions (entries, exits,
    device usage, etc.).

    Attributes:
        history_size: Number of past detection snapshots retained.
        debounce_seconds: Minimum interval before the same event fires again.
    """

    def __init__(
        self,
        history_size: int = HISTORY_SIZE,
        debounce_seconds: float = DEBOUNCE_SECONDS,
    ) -> None:
        """Initialise the tracker with empty state.

        Args:
            history_size: How many past detection snapshots to keep.
            debounce_seconds: Minimum time between repeated event firings.
        """
        self.history_size = history_size
        self.debounce_seconds = debounce_seconds

        self._history: deque[list[Detection]] = deque(maxlen=history_size)

        # Current scene state
        self.person_count: int = 0
        self.prev_person_count: int = 0
        self.phone_detected: bool = False
        self.laptop_detected: bool = False
        self.room_empty: bool = True
        self.detected_labels: set[str] = set()

        # Debounce tracker: event_name → last fire timestamp
        self._last_event_time: dict[str, float] = {}

    # ── Private helpers ────────────────────────────────────────────────────────

    def _can_fire(self, event_name: str) -> bool:
        """Check whether an event has passed its debounce window.

        Args:
            event_name: The string identifier of the event.

        Returns:
            ``True`` if the event may fire; ``False`` if it is still throttled.
        """
        last = self._last_event_time.get(event_name, 0.0)
        return (time.monotonic() - last) >= self.debounce_seconds

    def _fire(self, event_name: str, events: list[str]) -> None:
        """Record an event if debounce allows, appending to ``events``.

        Args:
            event_name: The string identifier of the event.
            events: Accumulator list that receives the event string.
        """
        if self._can_fire(event_name):
            events.append(event_name)
            self._last_event_time[event_name] = time.monotonic()
            logger.info("🔔 EVENT: %s", event_name)

    # ── Public interface ───────────────────────────────────────────────────────

    def update(self, detections: list[Detection]) -> list[str]:
        """Process a new detection frame and return any events that fired.

        Args:
            detections: List of :class:`~detection.detector.Detection` objects
                from the current frame.

        Returns:
            A list of event name strings that occurred during this update.
        """
        self._history.append(detections)
        self.prev_person_count = self.person_count

        # Rebuild current state from detections
        self.detected_labels = {d.label for d in detections}
        self.person_count = sum(1 for d in detections if d.label == "person")
        self.phone_detected = "cell phone" in self.detected_labels
        self.laptop_detected = "laptop" in self.detected_labels
        self.room_empty = self.person_count == 0

        fired_events: list[str] = []

        # ── Person-count transitions ───────────────────────────────────────────
        if self.person_count > self.prev_person_count:
            self._fire(EVENT_PERSON_ENTERED, fired_events)

        if self.person_count < self.prev_person_count:
            self._fire(EVENT_PERSON_LEFT, fired_events)

        if self.person_count == 0:
            self._fire(EVENT_ROOM_EMPTY, fired_events)

        if self.person_count > 0 and self.prev_person_count == 0:
            self._fire(EVENT_ROOM_OCCUPIED, fired_events)

        # ── Activity events ────────────────────────────────────────────────────
        if self.person_count >= GROUP_THRESHOLD:
            self._fire(EVENT_GROUP_ACTIVITY, fired_events)

        if self.phone_detected and self.person_count >= 1:
            self._fire(EVENT_PHONE_USAGE, fired_events)

        if self.laptop_detected and self.person_count >= 1:
            self._fire(EVENT_LAPTOP_USAGE, fired_events)

        return fired_events

    def get_scene_snapshot(self) -> dict:
        """Return a structured snapshot of the current scene state.

        Returns:
            A dictionary with all current tracking state values, suitable for
            passing to a summary generator.
        """
        # Collect non-person objects detected
        object_labels = sorted(
            lbl for lbl in self.detected_labels if lbl != "person"
        )
        return {
            "person_count": self.person_count,
            "prev_person_count": self.prev_person_count,
            "phone_detected": self.phone_detected,
            "laptop_detected": self.laptop_detected,
            "room_empty": self.room_empty,
            "detected_labels": sorted(self.detected_labels),
            "object_list": object_labels,
            "group_activity": self.person_count >= GROUP_THRESHOLD,
        }
