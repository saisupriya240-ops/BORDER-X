"""Automated tests for BORDER-X Phase 1 video processing pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from border_x.cli import main as cli_main
from border_x.video_processor import (
    DEFAULT_FPS,
    VideoProcessingError,
    extract_metadata,
    process_video,
)


def _create_synthetic_video(
    path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 15.0,
    num_frames: int = 10,
) -> Path:
    """Generate a synthetic MP4 video for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test video"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 20) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_process_video_success(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "sample.mp4", width=320, height=240, fps=15.0, num_frames=10)
    output_dir = tmp_path / "out"

    result = process_video(input_path=input_path, output_dir=output_dir)

    assert result.output_path.exists()
    assert result.frames_processed == 10
    assert result.metadata.width == 320
    assert result.metadata.height == 240
    assert result.metadata.fps == pytest.approx(15.0, abs=0.5)

    cap = cv2.VideoCapture(str(result.output_path))
    try:
        assert cap.isOpened()
        out_meta = extract_metadata(cap)
        assert out_meta.width == 320
        assert out_meta.height == 240
        assert out_meta.fps == pytest.approx(15.0, abs=0.5)
        assert out_meta.frame_count == 10
    finally:
        cap.release()


def test_invalid_input_path(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError):
        process_video(input_path=missing, output_dir=tmp_path / "out")


def test_unopenable_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "not_a_video.mp4"
    bad_file.write_text("this is not a video", encoding="utf-8")

    with pytest.raises(VideoProcessingError):
        process_video(input_path=bad_file, output_dir=tmp_path / "out")


def test_extract_metadata_handles_missing_fps_and_invalid_dimensions() -> None:
    mock_cap = MagicMock(spec=cv2.VideoCapture)
    mock_cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FRAME_WIDTH: 640.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
        cv2.CAP_PROP_FPS: 0.0,
        cv2.CAP_PROP_FRAME_COUNT: -1.0,
    }[prop]

    meta = extract_metadata(mock_cap)
    assert meta.width == 640
    assert meta.height == 480
    assert meta.fps == DEFAULT_FPS
    assert meta.frame_count == 0

    mock_cap_bad = MagicMock(spec=cv2.VideoCapture)
    mock_cap_bad.get.side_effect = lambda prop: 0.0
    with pytest.raises(VideoProcessingError):
        extract_metadata(mock_cap_bad)


def test_writer_failure_releases_resources(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "sample.mp4", num_frames=3)

    mock_writer = MagicMock(spec=cv2.VideoWriter)
    mock_writer.isOpened.return_value = False

    with patch("border_x.video_processor.cv2.VideoWriter", return_value=mock_writer):
        with pytest.raises(VideoProcessingError, match="Failed to initialize VideoWriter"):
            process_video(input_path=input_path, output_dir=tmp_path / "out")

    mock_writer.release.assert_called_once()


def test_cli_success_and_failure(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "cli_sample.mp4", num_frames=5)
    output_dir = tmp_path / "cli_out"

    exit_code = cli_main([str(input_path), "--output-dir", str(output_dir)])
    assert exit_code == 0
    assert (output_dir / "cli_sample_processed.mp4").exists()

    err_code = cli_main([str(tmp_path / "missing.mp4"), "--output-dir", str(output_dir)])
    assert err_code == 1
