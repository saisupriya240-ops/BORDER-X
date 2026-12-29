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


def test_source_overwrite_prevented(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "source.mp4", num_frames=4)
    original_bytes = input_path.read_bytes()

    with pytest.raises(VideoProcessingError, match="protected file"):
        process_video(
            input_path=input_path,
            output_dir=tmp_path,
            output_filename="source.mp4",
        )

    assert input_path.read_bytes() == original_bytes


def test_invalid_fourcc_rejected(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "sample.mp4", num_frames=2)
    with pytest.raises(VideoProcessingError, match="Invalid FourCC codec"):
        process_video(input_path=input_path, output_dir=tmp_path / "out", codec="mp4")


def test_phase1_does_not_import_ultralytics(tmp_path: Path) -> None:
    import subprocess
    import sys

    input_path = _create_synthetic_video(tmp_path / "phase1_only.mp4", num_frames=2)
    out_dir = tmp_path / "out"
    code = (
        "import sys; "
        "from border_x.video_processor import process_video; "
        f"res = process_video(r'{input_path}', r'{out_dir}'); "
        "assert res.frames_processed == 2; "
        "assert 'ultralytics' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_writer_release_failure_after_success_raises(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "release_fail.mp4", num_frames=2)
    mock_writer = MagicMock(spec=cv2.VideoWriter)
    mock_writer.isOpened.return_value = True
    mock_writer.write.return_value = None
    mock_writer.release.side_effect = RuntimeError("disk full on close")

    with patch("border_x.video_processor.cv2.VideoWriter", return_value=mock_writer):
        with pytest.raises(VideoProcessingError, match="Failed to finalize output video"):
            process_video(input_path=input_path, output_dir=tmp_path / "out")

    with patch("border_x.video_processor.cv2.VideoWriter", return_value=mock_writer):
        exit_code = cli_main([str(input_path), "--output-dir", str(tmp_path / "out_cli")])
        assert exit_code == 1


def test_writer_release_failure_does_not_mask_original_error(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "mask_check.mp4", num_frames=2)
    mock_writer = MagicMock(spec=cv2.VideoWriter)
    mock_writer.isOpened.return_value = True
    mock_writer.write.side_effect = RuntimeError("original write failure")
    mock_writer.release.side_effect = RuntimeError("secondary release failure")

    with patch("border_x.video_processor.cv2.VideoWriter", return_value=mock_writer):
        with pytest.raises(RuntimeError, match="original write failure"):
            process_video(input_path=input_path, output_dir=tmp_path / "out")


def test_hardlink_source_overwrite_prevented(tmp_path: Path) -> None:
    import os

    input_path = _create_synthetic_video(tmp_path / "source.mp4", num_frames=3)
    original_bytes = input_path.read_bytes()
    hardlink_dir = tmp_path / "out"
    hardlink_dir.mkdir()
    hardlink_path = hardlink_dir / "alias.mp4"

    try:
        os.link(input_path, hardlink_path)
    except OSError as exc:
        pytest.skip(f"Hard links not supported in this environment: {exc}")

    with pytest.raises(VideoProcessingError, match="protected file"):
        process_video(
            input_path=input_path,
            output_dir=hardlink_dir,
            output_filename="alias.mp4",
        )

    assert input_path.read_bytes() == original_bytes


def test_filesystem_oserror_translated(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "perm.mp4", num_frames=2)

    with patch.object(Path, "resolve", side_effect=PermissionError("access denied")):
        with pytest.raises(VideoProcessingError, match="Filesystem error"):
            process_video(input_path=input_path, output_dir=tmp_path / "out")


def test_output_cannot_overwrite_config_file(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "clip.mp4", num_frames=2)
    cfg = tmp_path / "config.json"
    cfg.write_text('{"zones": [], "lines": []}', encoding="utf-8")
    original_bytes = cfg.read_bytes()

    with patch("border_x.video_processor.cv2.VideoWriter") as writer_cls:
        with pytest.raises(VideoProcessingError, match="protected file"):
            process_video(
                input_path=input_path,
                output_dir=tmp_path,
                output_filename="config.json",
                protected_paths=[cfg],
            )
    writer_cls.assert_not_called()
    assert cfg.read_bytes() == original_bytes


def test_direct_api_protects_loaded_analytics_config_without_protected_paths(tmp_path: Path) -> None:
    from border_x.events import load_analytics_config

    input_path = _create_synthetic_video(tmp_path / "clip.mp4", num_frames=2)
    cfg = tmp_path / "config.json"
    cfg.write_text('{"zones": [], "lines": []}', encoding="utf-8")
    original_bytes = cfg.read_bytes()
    loaded_cfg = load_analytics_config(cfg)
    assert loaded_cfg.source_path == cfg.resolve()

    with patch("border_x.video_processor.cv2.VideoWriter") as writer_cls:
        with pytest.raises(VideoProcessingError, match="protected file"):
            process_video(
                input_path=input_path,
                output_dir=tmp_path,
                output_filename="config.json",
                analytics_config=loaded_cfg,
            )
    writer_cls.assert_not_called()
    assert cfg.read_bytes() == original_bytes


def test_direct_api_protects_loaded_analytics_config_alias(tmp_path: Path) -> None:
    import os
    from border_x.events import load_analytics_config

    input_path = _create_synthetic_video(tmp_path / "clip.mp4", num_frames=2)
    cfg = tmp_path / "config.json"
    cfg.write_text('{"zones": [], "lines": []}', encoding="utf-8")
    original_bytes = cfg.read_bytes()
    loaded_cfg = load_analytics_config(cfg)

    alias = tmp_path / "alias.mp4"
    try:
        os.link(cfg, alias)
    except OSError:
        try:
            os.symlink(cfg, alias)
        except OSError as exc:
            pytest.skip(f"Hard links and symlinks not supported in this environment: {exc}")

    with patch("border_x.video_processor.cv2.VideoWriter") as writer_cls:
        with pytest.raises(VideoProcessingError, match="protected file"):
            process_video(
                input_path=input_path,
                output_dir=tmp_path,
                output_filename="alias.mp4",
                analytics_config=loaded_cfg,
            )
    writer_cls.assert_not_called()
    assert cfg.read_bytes() == original_bytes


def test_manual_analytics_config_without_source_path_works(tmp_path: Path) -> None:
    from border_x.events import AnalyticsConfig

    input_path = _create_synthetic_video(tmp_path / "clip.mp4", num_frames=2)
    manual_cfg = AnalyticsConfig()
    assert manual_cfg.source_path is None

    result = process_video(
        input_path=input_path,
        output_dir=tmp_path / "out",
        analytics_config=manual_cfg,
    )
    assert result.output_path.exists()
    assert result.frames_processed == 2


def test_cli_protects_config_without_events_out(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "clip.mp4", num_frames=2)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cfg = out_dir / "clip_processed.mp4"
    cfg.write_text('{"zones": [], "lines": []}', encoding="utf-8")
    original_bytes = cfg.read_bytes()

    with patch("border_x.cli.PersonTracker") as tracker_cls, patch(
        "border_x.video_processor.cv2.VideoWriter"
    ) as writer_cls:
        code = cli_main(
            [str(input_path), "--track", "--config", str(cfg), "--output-dir", str(out_dir)]
        )
    assert code == 1
    tracker_cls.assert_called_once()
    writer_cls.assert_not_called()
    assert cfg.read_bytes() == original_bytes








def test_output_cannot_overwrite_config_hardlink_or_symlink(tmp_path: Path) -> None:
    import os

    input_path = _create_synthetic_video(tmp_path / "clip.mp4", num_frames=2)
    cfg = tmp_path / "config.json"
    cfg.write_text('{"zones": [], "lines": []}', encoding="utf-8")
    original_bytes = cfg.read_bytes()

    alias = tmp_path / "alias.mp4"
    created = False
    try:
        os.link(cfg, alias)
        created = True
    except OSError:
        try:
            os.symlink(cfg, alias)
            created = True
        except OSError as exc:
            pytest.skip(f"Hard links and symlinks not supported in this environment: {exc}")

    assert created
    with patch("border_x.video_processor.cv2.VideoWriter") as writer_cls:
        with pytest.raises(VideoProcessingError, match="protected file"):
            process_video(
                input_path=input_path,
                output_dir=tmp_path,
                output_filename="alias.mp4",
                protected_paths=[cfg],
            )
    writer_cls.assert_not_called()
    assert cfg.read_bytes() == original_bytes






