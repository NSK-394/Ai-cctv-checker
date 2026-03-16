"""
detection/detector.py

Wraps YOLOv8 (ultralytics) for object detection, filtering detections to a
curated list of COCO classes relevant to a classroom / office environment.
Inference runs on a resized copy for speed, then scales bounding boxes back
to the original frame dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from utils.logger import setup_logger

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL_PATH: str = "yolov8n.pt"
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.45
INFERENCE_WIDTH: int = 640  # Width used for fast inference; H scales proportionally

# Class names to detect — subset of COCO-80
DEFAULT_TARGET_CLASSES: list[str] = [
    "person",
    "laptop",
    "cell phone",
    "chair",
    "backpack",
    "book",
    "cup",
    "bottle",
    "keyboard",
    "mouse",
]

logger = setup_logger("detector")


@dataclass
class Detection:
    """Represents a single object detection result.

    Attributes:
        label: Human-readable class name (e.g. ``"person"``).
        confidence: Detection confidence score in [0, 1].
        bbox: Bounding box as ``(x1, y1, x2, y2)`` in original frame pixels.
        class_id: COCO class integer ID.
    """

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    class_id: int


class ObjectDetector:
    """Wraps a YOLOv8 model to detect objects in video frames.

    The model runs inference on a width-resized copy of each frame for speed,
    then scales bounding-box coordinates back to the original resolution.

    Attributes:
        model_path: Path (string or ``pathlib.Path``) to the ``.pt`` weights file.
        confidence_threshold: Minimum confidence to keep a detection.
        target_classes: Set of class names to include; others are discarded.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        target_classes: list[str] | None = None,
    ) -> None:
        """Load (or download) the YOLOv8 model.

        Args:
            model_path: Filename or full path to ``.pt`` weights.
            confidence_threshold: Detections below this score are ignored.
            target_classes: Class names to keep. ``None`` uses the default set.
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.target_classes: set[str] = set(
            target_classes if target_classes is not None else DEFAULT_TARGET_CLASSES
        )

        logger.info("Loading YOLOv8 model: %s", model_path)
        try:
            self._model = YOLO(model_path)
            # Warm up the model with a blank frame so the first real call is fast
            dummy = np.zeros((INFERENCE_WIDTH, INFERENCE_WIDTH, 3), dtype=np.uint8)
            self._model(dummy, verbose=False)
            logger.info("YOLOv8 model loaded and warmed up.")
        except Exception as exc:
            logger.error("Failed to load YOLOv8 model: %s", exc, exc_info=True)
            raise

    # ── Public interface ───────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLOv8 inference on a BGR frame and return filtered detections.

        Args:
            frame: BGR image as a NumPy array (original resolution).

        Returns:
            A list of :class:`Detection` objects for the target classes.
        """
        orig_h, orig_w = frame.shape[:2]

        # Resize for fast inference
        scale = INFERENCE_WIDTH / orig_w
        infer_h = int(orig_h * scale)
        small_frame = cv2.resize(frame, (INFERENCE_WIDTH, infer_h))

        try:
            results = self._model(small_frame, verbose=False, conf=self.confidence_threshold)
        except Exception as exc:
            logger.error("YOLOv8 inference error: %s", exc, exc_info=True)
            return []

        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self._model.names.get(class_id, "unknown")
                if label not in self.target_classes:
                    continue

                conf = float(box.conf[0])
                # Scale bbox back to original resolution
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1 = int(x1 / scale)
                y1 = int(y1 / scale)
                x2 = int(x2 / scale)
                y2 = int(y2 / scale)

                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        class_id=class_id,
                    )
                )

        return detections
