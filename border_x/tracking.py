"""ByteTrack person tracking module for BORDER-X Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from border_x.detection import (
    DEFAULT_CONFIDENCE,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_MODEL_NAME,
    PERSON_CLASS_ID,
    clamp_bbox,
)

DEFAULT_TRACKER_CONFIG = "bytetrack.yaml"


class TrackingError(RuntimeError):
    """Raised when YOLO/ByteTrack initialization or tracking fails."""


@dataclass(frozen=True)
class TrackedPerson:
    """Structured tracked person observation for a single frame."""

    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "person"

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Return the bottom-center reference point of the bounding box."""
        return ((self.x1 + self.x2) / 2.0, float(self.y2))


class PersonTracker:
    """Reusable Ultralytics YOLO + ByteTrack person tracker with local session state."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        confidence: float = DEFAULT_CONFIDENCE,
        imgsz: int = DEFAULT_IMGSZ,
        device: str = DEFAULT_DEVICE,
        tracker_config: str = DEFAULT_TRACKER_CONFIG,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not math.isfinite(confidence) or not (0.0 < confidence <= 1.0):
            raise ValueError(f"confidence must be finite and in (0.0, 1.0], got {confidence}.")
        if imgsz <= 0:
            raise ValueError(f"imgsz must be a positive integer, got {imgsz}.")
        if not device or not device.strip():
            raise ValueError("device must be a non-empty string.")
        if not tracker_config or not tracker_config.strip():
            raise ValueError("tracker_config must be a non-empty string.")

        self.model_name = model_name
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device
        self.tracker_config = tracker_config

        try:
            from ultralytics import YOLO

            self._model = YOLO(model_name)
        except Exception as exc:
            raise TrackingError(f"Failed to load YOLO model '{model_name}': {exc}") from exc

    def reset(self) -> None:
        """Reset per-job ByteTrack state without reloading model weights."""
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        """Run person detection and ByteTrack association on a single BGR frame."""
        if frame is None or frame.size == 0:
            return []

        frame_height, frame_width = frame.shape[:2]
        try:
            results = self._model.track(
                source=frame,
                conf=self.confidence,
                imgsz=self.imgsz,
                device=self.device,
                classes=[PERSON_CLASS_ID],
                persist=True,
                tracker=self.tracker_config,
                verbose=False,
            )
        except Exception as exc:
            raise TrackingError(
                f"YOLO tracking failed for model '{self.model_name}': {exc}"
            ) from exc

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return []

        tracked: list[TrackedPerson] = []
        try:
            xyxy_list = boxes.xyxy.tolist()
            conf_list = boxes.conf.tolist()
            cls_list = boxes.cls.tolist()
            id_list = boxes.id.tolist()
        except Exception as exc:
            raise TrackingError(
                f"Malformed YOLO tracking output for model '{self.model_name}': {exc}"
            ) from exc

        for coords, conf, cls_id, raw_id in zip(xyxy_list, conf_list, cls_list, id_list):
            if not math.isfinite(cls_id) or not float(cls_id).is_integer() or int(cls_id) != PERSON_CLASS_ID:
                continue
            if not math.isfinite(raw_id) or not float(raw_id).is_integer() or int(raw_id) < 0:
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
            tracked.append(
                TrackedPerson(
                    track_id=int(raw_id),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=score,
                    label="person",
                )
            )

        return tracked
