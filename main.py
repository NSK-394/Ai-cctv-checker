"""
main.py

Entry point for the AI-Powered Real-Time CCTV Room Analysis System.

Orchestrates webcam capture, YOLOv8 object detection, scene tracking,
AI-generated summaries, and the HUD overlay, all in a single main loop
targeting ≥15 FPS on a CPU-only consumer laptop.

Usage:
    python main.py

Press 'q' in the display window to exit cleanly.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# ── Load environment variables before importing dependent modules ──────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional; env vars can still be set manually

# ── Project imports ────────────────────────────────────────────────────────────
import cv2

from camera.capture import WebcamCapture
from detection.detector import ObjectDetector
from detection.tracker import SceneTracker
from display.hud import HUDRenderer
from ai_summary.rule_engine import generate_rule_based_summary
from utils.logger import setup_logger

# ── Constants ──────────────────────────────────────────────────────────────────
WINDOW_TITLE: str = "AI CCTV Monitor"
QUIT_KEY: str = "q"

RULE_SUMMARY_INTERVAL: float = 3.0   # Seconds between rule-based summary refreshes
LLM_SUMMARY_INTERVAL: float = 8.0    # Seconds between LLM summary refreshes (also enforced inside LLMSummary)

MAX_RECENT_EVENTS: int = 10          # Maximum event strings retained for the ticker

# ── Logger ─────────────────────────────────────────────────────────────────────
log_level = os.getenv("LOG_LEVEL", "INFO")
logger = setup_logger("main", level=log_level)


def _load_config() -> dict:
    """Read configuration from environment variables.

    Returns:
        A dict with keys: ``camera_index``, ``confidence``, ``summary_interval``,
        ``openai_api_key``.
    """
    return {
        "camera_index": int(os.getenv("CAMERA_INDEX", "0")),
        "confidence": float(os.getenv("DETECTION_CONFIDENCE", "0.45")),
        "summary_interval": float(os.getenv("SUMMARY_INTERVAL_SECONDS", str(LLM_SUMMARY_INTERVAL))),
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
    }


def _init_llm(api_key: str):
    """Attempt to initialise the LLM summary engine.

    Args:
        api_key: OpenAI API key string (may be empty).

    Returns:
        An :class:`~ai_summary.llm_summary.LLMSummary` instance, or ``None``
        if no key is provided or the package is unavailable.
    """
    if not api_key:
        logger.info("No OPENAI_API_KEY found — using rule-based summaries only.")
        return None
    try:
        from ai_summary.llm_summary import LLMSummary  # noqa: PLC0415
        llm = LLMSummary(api_key=api_key)
        logger.info("LLM summary engine initialised (GPT-4o-mini).")
        return llm
    except Exception as exc:
        logger.error("Failed to initialise LLM: %s — falling back to rule engine.", exc)
        return None


def main() -> None:
    """Application entry point — runs the AI CCTV main loop."""

    logger.info("=" * 60)
    logger.info("AI-Powered CCTV Room Analysis System — Starting")
    logger.info("=" * 60)

    config = _load_config()

    # ── Initialise components ──────────────────────────────────────────────────
    camera = WebcamCapture(camera_index=config["camera_index"])
    detector = ObjectDetector(confidence_threshold=config["confidence"])
    tracker = SceneTracker()
    hud = HUDRenderer()
    llm = _init_llm(config["openai_api_key"])

    logger.info("All components initialised. Starting webcam...")
    try:
        camera.start()
    except RuntimeError as exc:
        logger.error("Camera error: %s", exc)
        sys.exit(1)

    logger.info("Press 'q' in the video window to exit.")

    # ── State for the main loop ────────────────────────────────────────────────
    summary_text: str = "Initialising AI CCTV system..."
    recent_events: list[str] = []
    last_summary_time: float = 0.0
    frame_count: int = 0

    try:
        while True:
            # ── a. Capture frame ───────────────────────────────────────────────
            try:
                frame = camera.read_frame()
            except RuntimeError as exc:
                logger.error("Frame read error: %s", exc)
                break

            fps = camera.get_fps()
            frame_count += 1

            # ── b. Object detection ────────────────────────────────────────────
            detections = detector.detect(frame)

            # ── c. Scene tracking + events ─────────────────────────────────────
            fired_events = tracker.update(detections)

            # ── d. Log fired events ────────────────────────────────────────────
            for event in fired_events:
                recent_events.append(event)
                if len(recent_events) > MAX_RECENT_EVENTS:
                    recent_events.pop(0)

            # ── e. Get scene snapshot ──────────────────────────────────────────
            snapshot = tracker.get_scene_snapshot()

            # ── f. Generate summary on interval ───────────────────────────────
            now = time.monotonic()
            summary_interval = (
                config["summary_interval"] if llm else RULE_SUMMARY_INTERVAL
            )
            if now - last_summary_time >= summary_interval:
                new_summary: str | None = None

                if llm:
                    new_summary = llm.generate(snapshot, fired_events)
                    logger.debug("LLM summary generated.")

                # Fall back to rule engine if LLM is absent or failed
                if new_summary is None:
                    new_summary = generate_rule_based_summary(snapshot)

                summary_text = new_summary
                last_summary_time = now

            # ── g. Render HUD ──────────────────────────────────────────────────
            annotated = hud.render(
                frame=frame,
                detections=detections,
                summary=summary_text,
                events=recent_events,
                fps=fps,
                person_count=snapshot["person_count"],
            )

            # ── h. Display ─────────────────────────────────────────────────────
            cv2.imshow(WINDOW_TITLE, annotated)

            # ── i. Quit on 'q' ─────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord(QUIT_KEY):
                logger.info("Quit key pressed — shutting down.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")

    finally:
        # ── 6. Clean shutdown ──────────────────────────────────────────────────
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Session ended. Total frames processed: %d", frame_count)
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
