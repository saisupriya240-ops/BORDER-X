"""Core OpenCV video processing logic for BORDER-X Phase 1."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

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


def extract_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    """Extract and validate width, height, FPS, and frame count from a VideoCapture."""
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        raise VideoProcessingError(
            f"Invalid or missing video dimensions: width={width}, height={height}."
        )

    fps = DEFAULT_FPS if (math.isnan(raw_fps) or math.isinf(raw_fps) or raw_fps <= 0) else raw_fps
    frame_count = max(0, raw_frame_count)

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
) -> ProcessingResult:
    """Read a recorded video, overlay frame numbers, and write the processed video."""
    source = Path(input_path)
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Input video file does not exist: {source}")

    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None

    try:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise VideoProcessingError(f"Failed to open input video: {source}")

        metadata = extract_metadata(capture)

        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        filename = output_filename or f"{source.stem}_processed.mp4"
        output_path = target_dir / filename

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
        while True:
            ret, frame = capture.read()
            if not ret or frame is None:
                break

            frames_processed += 1
            annotated = draw_frame_number(frame, frames_processed)
            write_ok = writer.write(annotated)
            if write_ok is False:
                raise VideoProcessingError(
                    f"Failed while writing frame {frames_processed} to: {output_path}"
                )

        if frames_processed == 0:
            raise VideoProcessingError(f"No frames could be read from input video: {source}")

        return ProcessingResult(
            output_path=output_path,
            metadata=metadata,
            frames_processed=frames_processed,
        )
    finally:
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
