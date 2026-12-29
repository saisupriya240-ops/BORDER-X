"""CLI entry point for BORDER-X Phase 1 video processing."""

from __future__ import annotations

import argparse
from pathlib import Path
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
from border_x.events import (
    ConfigError,
    EventExportError,
    export_events_json,
    load_analytics_config,
    validate_events_export_path,
)
from border_x.tracking import PersonTracker, TrackingError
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
        "--track",
        action="store_true",
        help="Enable ByteTrack person tracking and optional zone/line event detection.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to JSON configuration file for restricted zones and directed lines.",
    )
    parser.add_argument(
        "--events-out",
        default=None,
        help="Optional path to export detected events as JSON.",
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
        if args.detect and args.track:
            raise ValueError("Cannot combine --detect and --track; choose one mode.")
        if args.config is not None and not args.track:
            raise ValueError("--config requires --track mode.")
        if args.events_out is not None and not args.track:
            raise ValueError("--events-out requires --track mode.")

        if args.events_out is not None:
            source_path = Path(args.input_video)
            expected_video_out = Path(args.output_dir) / f"{source_path.stem}_processed.mp4"
            protected = [source_path, expected_video_out]
            if args.config is not None:
                protected.append(Path(args.config))
            validate_events_export_path(args.events_out, protected)

        detector: PersonDetector | None = None
        tracker: PersonTracker | None = None
        analytics_config = None

        if args.track:
            if args.config is not None:
                analytics_config = load_analytics_config(args.config)
            tracker = PersonTracker(
                model_name=args.model,
                confidence=args.confidence,
                imgsz=args.imgsz,
                device=args.device,
            )
        elif args.detect:
            detector = PersonDetector(
                model_name=args.model,
                confidence=args.confidence,
                imgsz=args.imgsz,
                device=args.device,
            )

        protected_video_targets = [Path(args.config)] if args.config is not None else []
        result = process_video(
            input_path=args.input_video,
            output_dir=args.output_dir,
            codec=args.codec,
            detector=detector,
            tracker=tracker,
            analytics_config=analytics_config,
            protected_paths=protected_video_targets,
        )

        if args.events_out is not None:
            export_events_json(result.events, args.events_out)
    except (
        FileNotFoundError,
        ValueError,
        ConfigError,
        EventExportError,
        DetectionError,
        TrackingError,
        VideoProcessingError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.track:
        print(
            f"Processed {result.frames_processed} frames "
            f"({result.metadata.width}x{result.metadata.height} @ {result.metadata.fps:.2f} FPS) "
            f"| Tracked observations: {result.total_detections} "
            f"| Unique track IDs observed: {result.unique_track_ids} "
            f"| Events: {len(result.events)} "
            f"| Duration: {result.duration_seconds:.2f}s "
            f"| Processing FPS: {result.average_fps:.2f} "
            f"-> {result.output_path}"
        )
    else:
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
