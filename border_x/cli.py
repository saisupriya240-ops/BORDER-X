"""CLI entry point for BORDER-X Phase 1 video processing."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        result = process_video(
            input_path=args.input_video,
            output_dir=args.output_dir,
            codec=args.codec,
        )
    except (FileNotFoundError, VideoProcessingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {result.frames_processed} frames "
        f"({result.metadata.width}x{result.metadata.height} @ {result.metadata.fps:.2f} FPS) "
        f"-> {result.output_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
