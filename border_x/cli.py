"""CLI entry point for BORDER-X Phase 1 video processing."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from border_x.detection import (
    DEFAULT_CONFIDENCE,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_MODEL_NAME,
    DetectionError,
    PersonDetector,
)
from border_x.video_processor import VideoProcessingError, process_video


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the video processing CLI."""
    parser = argparse.ArgumentParser(
        description="BORDER-X Phase 1: Annotate recorded video frames with frame numbers."
    )
    parser.add_argument(
        "input_video",
        help="Path to the input video file.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="output",
        help="Directory where the processed video will be saved (default: output).",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec for VideoWriter (default: mp4v).",
    )
    parser.add_argument(
        "--detect",
        action="store_true",
        help="Enable YOLO person detection.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"YOLO model name or weights path (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Detection confidence threshold in (0.0, 1.0] (default: {DEFAULT_CONFIDENCE}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"YOLO inference image size (default: {DEFAULT_IMGSZ}).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help=f"Inference device, e.g. 'cpu' or '0' (default: {DEFAULT_DEVICE}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        detector: PersonDetector | None = None
        if args.detect:
            detector = PersonDetector(
                model_name=args.model,
                confidence=args.confidence,
                imgsz=args.imgsz,
                device=args.device,
            )

        result = process_video(
            input_path=args.input_video,
            output_dir=args.output_dir,
            codec=args.codec,
            detector=detector,
        )
    except (FileNotFoundError, ValueError, DetectionError, VideoProcessingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {result.frames_processed} frames "
        f"({result.metadata.width}x{result.metadata.height} @ {result.metadata.fps:.2f} FPS) "
        f"| Person observations: {result.total_detections} "
        f"| Duration: {result.duration_seconds:.2f}s "
        f"| Processing FPS: {result.average_fps:.2f} "
        f"-> {result.output_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
