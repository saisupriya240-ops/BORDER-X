"""YOLO person detection module for BORDER-X Phase 2."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np

DEFAULT_MODEL_NAME = "yolo11n.pt"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMGSZ = 640
DEFAULT_DEVICE = "cpu"
PERSON_CLASS_ID = 0


class DetectionError(RuntimeError):
    """Raised when YOLO model loading or inference fails."""


@dataclass(frozen=True)
class Detection:
    """Structured person detection result for a single frame."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "person"


def clamp_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int] | None:
    """Clamp bounding-box coordinates to frame boundaries.

    Returns None if the clamped box has zero or negative area.
    """
    if frame_width <= 0 or frame_height <= 0:
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None

    cx1 = max(0, min(int(round(x1)), frame_width - 1))
    cy1 = max(0, min(int(round(y1)), frame_height - 1))
    cx2 = max(0, min(int(round(x2)), frame_width - 1))
    cy2 = max(0, min(int(round(y2)), frame_height - 1))

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    return cx1, cy1, cx2, cy2


class PersonDetector:
    """Reusable Ultralytics YOLO person detector."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        confidence: float = DEFAULT_CONFIDENCE,
        imgsz: int = DEFAULT_IMGSZ,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not math.isfinite(confidence) or not (0.0 < confidence <= 1.0):
            raise ValueError(f"confidence must be finite and in (0.0, 1.0], got {confidence}.")
        if imgsz <= 0:
            raise ValueError(f"imgsz must be a positive integer, got {imgsz}.")
        if not device or not device.strip():
            raise ValueError("device must be a non-empty string.")

        self.model_name = model_name
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device

        try:
            from ultralytics import YOLO

            self._model = YOLO(model_name)
        except Exception as exc:
            raise DetectionError(f"Failed to load YOLO model '{model_name}': {exc}") from exc

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run person detection on a single BGR frame."""
        if frame is None or frame.size == 0:
            return []

        frame_height, frame_width = frame.shape[:2]
        try:
            results = self._model.predict(
                source=frame,
                conf=self.confidence,
                imgsz=self.imgsz,
                device=self.device,
                classes=[PERSON_CLASS_ID],
                verbose=False,
            )
        except Exception as exc:
            raise DetectionError(
                f"YOLO inference failed for model '{self.model_name}': {exc}"
            ) from exc

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: list[Detection] = []
        try:
            xyxy_list = boxes.xyxy.tolist()
            conf_list = boxes.conf.tolist()
            cls_list = boxes.cls.tolist()
        except Exception as exc:
            raise DetectionError(
                f"Malformed YOLO detection output for model '{self.model_name}': {exc}"
            ) from exc

        for coords, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            if not math.isfinite(cls_id) or int(cls_id) != PERSON_CLASS_ID:
                continue
            score = float(conf)
            if not math.isfinite(score) or not (0.0 <= score <= 1.0) or score < self.confidence:
                continue

            clamped = clamp_bbox(
                coords[0],
                coords[1],
                coords[2],
                coords[3],
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if clamped is None:
                continue

            x1, y1, x2, y2 = clamped
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=score,
                    label="person",
                )
            )

        return detections


def draw_detections(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Draw person bounding boxes, labels, and confidence scores on a copy of the frame."""
    annotated = frame.copy()
    box_color = (0, 220, 0)
    text_color = (0, 0, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    for det in detections:
        cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), box_color, 2)
        label_text = f"{det.label} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        text_y = max(det.y1, text_h + baseline + 4)
        cv2.rectangle(
            annotated,
            (det.x1, text_y - text_h - baseline - 4),
            (det.x1 + text_w + 4, text_y),
            box_color,
            -1,
        )
        cv2.putText(
            annotated,
            label_text,
            (det.x1 + 2, text_y - baseline - 2),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return annotated
