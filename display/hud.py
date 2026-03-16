"""
display/hud.py

Renders the visual overlay on each frame: bounding boxes with labels,
a top-left informational HUD panel, a bottom banner with the AI summary,
and a scrolling event ticker in the top-right corner.
"""

from __future__ import annotations

import textwrap
import time
from datetime import datetime
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from detection.detector import Detection

# ── Constants ──────────────────────────────────────────────────────────────────
# BGR colours for each class
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person":     (0,   200,  0),    # Green
    "laptop":     (200, 100,  0),    # Blue-ish
    "cell phone": (0,   0,   220),   # Red
    "chair":      (150, 150, 150),   # Gray
    "backpack":   (0,   140, 255),   # Orange
    "book":       (255, 255,  0),    # Cyan
    "cup":        (180, 105,  255),  # Pink
    "bottle":     (100, 200, 200),   # Yellow-green
    "keyboard":   (255, 180,  50),   # Light blue
    "mouse":      (200, 50,  200),   # Magenta
}
DEFAULT_COLOR: tuple[int, int, int] = (0, 255, 255)  # Yellow fallback

# HUD panel geometry
HUD_PANEL_WIDTH: int = 260
HUD_PANEL_HEIGHT: int = 90
HUD_ALPHA: float = 0.55           # Transparency of the semi-transparent overlay

BANNER_HEIGHT_RATIO: float = 0.18  # Bottom banner as a fraction of frame height
BANNER_ALPHA: float = 0.60

EVENT_TICKER_MAX: int = 3
EVENT_TICKER_X_OFFSET: int = 10   # Pixels from the right edge

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_NORMAL: float = 0.55
FONT_SCALE_SMALL: float = 0.42
FONT_THICKNESS: int = 1
FONT_THICKNESS_BOLD: int = 2

SUMMARY_MAX_CHARS_PER_LINE: int = 72


class HUDRenderer:
    """Draws the AI CCTV heads-up display onto a video frame.

    All drawing is done in-place on a copy of the frame (to avoid mutating
    the original) using OpenCV primitives and alpha blending.
    """

    def render(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        summary: str,
        events: list[str],
        fps: float,
        person_count: int,
    ) -> np.ndarray:
        """Compose the full HUD overlay and return the annotated frame.

        Args:
            frame: Original BGR frame from the camera.
            detections: Current list of :class:`~detection.detector.Detection`.
            summary: AI or rule-based scene description text.
            events: List of recent event name strings (newest last).
            fps: Current measured FPS.
            person_count: Number of people currently detected.

        Returns:
            A new BGR frame with the HUD drawn on it.
        """
        output = frame.copy()
        h, w = output.shape[:2]

        self._draw_bounding_boxes(output, detections)
        self._draw_hud_panel(output, fps, person_count)
        self._draw_bottom_banner(output, summary, h, w)
        self._draw_event_ticker(output, events, w)

        return output

    # ── Internal draw helpers ──────────────────────────────────────────────────

    def _draw_bounding_boxes(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> None:
        """Draw bounding boxes and confidence labels for all detections.

        Args:
            frame: BGR frame to draw on (modified in place).
            detections: List of Detection objects.
        """
        for det in detections:
            color = CLASS_COLORS.get(det.label, DEFAULT_COLOR)
            x1, y1, x2, y2 = det.bbox

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            label_text = f"{det.label} {det.confidence:.0%}"
            (lw, lh), baseline = cv2.getTextSize(
                label_text, FONT, FONT_SCALE_NORMAL, FONT_THICKNESS
            )
            label_y = max(y1 - 4, lh + 4)
            cv2.rectangle(
                frame,
                (x1, label_y - lh - baseline - 2),
                (x1 + lw + 4, label_y + 2),
                color,
                cv2.FILLED,
            )
            # Label text
            cv2.putText(
                frame,
                label_text,
                (x1 + 2, label_y - baseline),
                FONT,
                FONT_SCALE_NORMAL,
                (0, 0, 0),
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

    def _draw_hud_panel(
        self, frame: np.ndarray, fps: float, person_count: int
    ) -> None:
        """Draw the top-left informational panel.

        Args:
            frame: BGR frame to draw on (modified in place).
            fps: Measured frames per second.
            person_count: Number of detected persons.
        """
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (8, 8),
            (8 + HUD_PANEL_WIDTH, 8 + HUD_PANEL_HEIGHT),
            (20, 20, 20),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, HUD_ALPHA, frame, 1 - HUD_ALPHA, 0, frame)

        timestamp = datetime.now().strftime("%H:%M:%S")
        lines = [
            f"FPS: {fps:.1f}",
            f"People: {person_count}",
            f"Time: {timestamp}",
            "AI CCTV Monitor",
        ]
        for i, line in enumerate(lines):
            color = (0, 255, 80) if i < 3 else (180, 180, 180)
            cv2.putText(
                frame,
                line,
                (16, 28 + i * 18),
                FONT,
                FONT_SCALE_NORMAL,
                color,
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

    def _draw_bottom_banner(
        self, frame: np.ndarray, summary: str, h: int, w: int
    ) -> None:
        """Draw the bottom banner with the AI summary text.

        Automatically word-wraps and reduces font size if the text is long.

        Args:
            frame: BGR frame to draw on (modified in place).
            summary: Scene description string.
            h: Frame height in pixels.
            w: Frame width in pixels.
        """
        banner_h = int(h * BANNER_HEIGHT_RATIO)
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (0, h - banner_h),
            (w, h),
            (15, 15, 15),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, BANNER_ALPHA, frame, 1 - BANNER_ALPHA, 0, frame)

        # Word-wrap the summary
        lines = textwrap.wrap(summary, width=SUMMARY_MAX_CHARS_PER_LINE)
        font_scale = FONT_SCALE_NORMAL if len(lines) <= 2 else FONT_SCALE_SMALL

        # Center text vertically in the banner
        line_height = int(font_scale * 30)
        total_text_h = len(lines) * line_height
        start_y = h - banner_h + (banner_h - total_text_h) // 2 + line_height

        for i, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (12, start_y + i * line_height),
                FONT,
                font_scale,
                (220, 220, 255),
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

    def _draw_event_ticker(
        self, frame: np.ndarray, events: list[str], w: int
    ) -> None:
        """Draw the most recent events as a ticker in the top-right corner.

        The most recent event is displayed brightest; older events are dimmer.

        Args:
            frame: BGR frame to draw on (modified in place).
            events: All recent event strings, newest last.
            w: Frame width in pixels.
        """
        if not events:
            return

        recent = events[-EVENT_TICKER_MAX:]  # Last N events
        # Brightest for most recent (last element)
        brightness_levels = [120, 170, 230]

        for i, event in enumerate(reversed(recent)):
            brightness = brightness_levels[min(i, len(brightness_levels) - 1)]
            color = (0, brightness, 255)  # Orange spectrum
            text = f"▶ {event}"
            (tw, _), _ = cv2.getTextSize(text, FONT, FONT_SCALE_SMALL, FONT_THICKNESS)
            x = w - tw - EVENT_TICKER_X_OFFSET - 10
            y = 30 + i * 22
            cv2.putText(
                frame,
                text,
                (x, y),
                FONT,
                FONT_SCALE_SMALL,
                color,
                FONT_THICKNESS,
                cv2.LINE_AA,
            )
