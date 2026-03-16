"""
camera/capture.py

Provides the WebcamCapture class which wraps OpenCV's VideoCapture with
OS-appropriate backend selection, FPS tracking, and clean resource management.
"""

from __future__ import annotations

import platform
import time
from collections import deque

import cv2
import numpy as np

from utils.logger import setup_logger

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_WIDTH: int = 1280
DEFAULT_HEIGHT: int = 720
DEFAULT_FPS: int = 30
FPS_WINDOW_SIZE: int = 30  # Rolling window for FPS measurement

logger = setup_logger("camera")


class WebcamCapture:
    """Manages webcam capture using OpenCV with OS-aware backend selection.

    Attributes:
        camera_index: Index of the camera device to open.
        width: Requested capture width in pixels.
        height: Requested capture height in pixels.
        fps: Requested capture frame rate.
    """

    def __init__(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
    ) -> None:
        """Initialise capture parameters without opening the device.

        Args:
            camera_index: Integer index of the camera (0 = default webcam).
            width: Desired frame width in pixels.
            height: Desired frame height in pixels.
            fps: Desired capture frame rate.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        self._cap: cv2.VideoCapture | None = None
        self._frame_times: deque = deque(maxlen=FPS_WINDOW_SIZE)

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _select_backend() -> int:
        """Return the best OpenCV capture backend for the current OS.

        Returns:
            An OpenCV backend constant (e.g. ``cv2.CAP_DSHOW`` on Windows).
        """
        os_name = platform.system()
        if os_name == "Windows":
            return cv2.CAP_DSHOW
        if os_name == "Darwin":
            return cv2.CAP_AVFOUNDATION
        return cv2.CAP_V4L2  # Linux default

    # ── Public interface ───────────────────────────────────────────────────────

    def start(self) -> None:
        """Open the camera device and configure resolution and frame rate.

        Raises:
            RuntimeError: If the camera cannot be opened.
        """
        backend = self._select_backend()
        logger.info(
            "Opening camera index %d with backend %s",
            self.camera_index,
            platform.system(),
        )
        self._cap = cv2.VideoCapture(self.camera_index, backend)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera at index {self.camera_index}.\n"
                "Troubleshooting:\n"
                "  • Check that no other application is using the webcam.\n"
                "  • Try a different camera_index (e.g. 1 or 2).\n"
                "  • On Windows, ensure the camera is not disabled in Device Manager.\n"
                "  • On Linux, confirm /dev/video0 exists and you have read permission."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info("Camera opened — actual resolution: %dx%d", actual_w, actual_h)

    def read_frame(self) -> np.ndarray:
        """Read the next frame from the camera.

        Returns:
            A BGR frame as a NumPy array.

        Raises:
            RuntimeError: If the camera is not started or frame reading fails.
        """
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera is not started. Call start() first.")

        ret, frame = self._cap.read()
        if not ret or frame is None:
            raise RuntimeError(
                "Failed to read frame from camera. The device may have been disconnected."
            )

        self._frame_times.append(time.monotonic())
        return frame

    def get_fps(self) -> float:
        """Calculate actual achieved FPS over the last rolling window.

        Returns:
            Measured frames per second, or 0.0 if insufficient data.
        """
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed

    def release(self) -> None:
        """Release the camera resource cleanly."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released.")
