"""Core OpenCV video processing logic for BORDER-X Phase 1."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from border_x.detection import PersonDetector

DEFAULT_FPS = 30.0


class VideoProcessingError(RuntimeError):
    """Raised when video opening, metadata extraction, or writing fails."""


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from an OpenCV VideoCapture."""

    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True)
class ProcessingResult:
    """Summary of a completed video processing run."""

    output_path: Path
    metadata: VideoMetadata
    frames_processed: int
    total_detections: int = 0
    duration_seconds: float = 0.0
    average_fps: float = 0.0


def extract_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    """Extract and validate width, height, FPS, and frame count from a VideoCapture."""
    raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if not math.isfinite(raw_width) or not math.isfinite(raw_height):
        raise VideoProcessingError(
            f"Non-finite video dimensions: width={raw_width}, height={raw_height}."
        )

    width = int(raw_width)
    height = int(raw_height)
    if width <= 0 or height <= 0:
        raise VideoProcessingError(
            f"Invalid or missing video dimensions: width={width}, height={height}."
        )

    fps = DEFAULT_FPS if (not math.isfinite(raw_fps) or raw_fps <= 0) else raw_fps
    frame_count = 0 if not math.isfinite(raw_frame_count) else max(0, int(raw_frame_count))

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
    )


def draw_frame_number(frame: np.ndarray, frame_number: int) -> np.ndarray:
    """Draw the current frame number onto a copy of the frame."""
    annotated = frame.copy()
    text = f"Frame: {frame_number}"
    origin = (16, 36)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8

    # Draw dark outline first for readability on bright backgrounds.
    cv2.putText(annotated, text, origin, font, font_scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(annotated, text, origin, font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated


def process_video(
    input_path: str | Path,
    output_dir: str | Path,
    output_filename: str | None = None,
    codec: str = "mp4v",
    detector: PersonDetector | None = None,
) -> ProcessingResult:
    """Read a recorded video, optionally run person detection, overlay frame numbers, and write output."""
    source = Path(input_path)
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Input video file does not exist: {source}")

    if not isinstance(codec, str) or len(codec) != 4 or not codec.isascii():
        raise VideoProcessingError(
            f"Invalid FourCC codec '{codec}': must be a 4-character ASCII string."
        )

    target_dir = Path(output_dir)
    filename = output_filename or f"{source.stem}_processed.mp4"
    output_path = target_dir / filename

    try:
        source_resolved = source.resolve()
        output_resolved = output_path.resolve()
        same_target = source_resolved == output_resolved
        if not same_target and output_resolved.exists():
            same_target = os.path.samefile(source_resolved, output_resolved)
    except OSError as exc:
        raise VideoProcessingError(
            f"Filesystem error while validating input/output paths: {exc}"
        ) from exc

    if same_target:
        raise VideoProcessingError(
            f"Output path cannot be the same as input video path: {output_path}"
        )

    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    start_time = time.perf_counter()
    processing_succeeded = False
    writer_release_error: Exception | None = None

    try:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise VideoProcessingError(f"Failed to open input video: {source}")

        metadata = extract_metadata(capture)

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VideoProcessingError(
                f"Failed to create output directory '{target_dir}': {exc}"
            ) from exc

        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            metadata.fps,
            (metadata.width, metadata.height),
        )
        if not writer.isOpened():
            raise VideoProcessingError(f"Failed to initialize VideoWriter for: {output_path}")

        frames_processed = 0
        total_detections = 0
        while True:
            ret, frame = capture.read()
            if not ret or frame is None:
                break

            frames_processed += 1
            annotated = frame
            if detector is not None:
                from border_x.detection import DetectionError, draw_detections

                try:
                    detections = detector.detect(annotated)
                except DetectionError:
                    raise
                except Exception as exc:
                    raise VideoProcessingError(
                        f"Detection failed on frame {frames_processed}: {exc}"
                    ) from exc
                total_detections += len(detections)
                annotated = draw_detections(annotated, detections)

            annotated = draw_frame_number(annotated, frames_processed)
            write_ok = writer.write(annotated)
            if write_ok is False:
                raise VideoProcessingError(
                    f"Failed while writing frame {frames_processed} to: {output_path}"
                )

        if frames_processed == 0:
            raise VideoProcessingError(f"No frames could be read from input video: {source}")

        duration_seconds = time.perf_counter() - start_time
        average_fps = frames_processed / duration_seconds if duration_seconds > 0 else 0.0
        processing_succeeded = True

        result = ProcessingResult(
            output_path=output_path,
            metadata=metadata,
            frames_processed=frames_processed,
            total_detections=total_detections,
            duration_seconds=duration_seconds,
            average_fps=average_fps,
        )
    finally:
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                writer_release_error = exc
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

    if processing_succeeded and writer_release_error is not None:
        raise VideoProcessingError(
            f"Failed to finalize output video '{output_path}': {writer_release_error}"
        ) from writer_release_error

    return result
