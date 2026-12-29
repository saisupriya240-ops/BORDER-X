"""Unit and smoke tests for BORDER-X Phase 3 ByteTrack person tracking."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from border_x.cli import main as cli_main
from border_x.detection import PERSON_CLASS_ID
from border_x.tracking import PersonTracker, TrackedPerson, TrackingError
from border_x.video_processor import process_video


class _FakeTrackedBoxes:
    def __init__(self, rows: list[tuple[list[float], float, int, int | None]]) -> None:
        self.xyxy = np.array([r[0] for r in rows], dtype=np.float32)
        self.conf = np.array([r[1] for r in rows], dtype=np.float32)
        self.cls = np.array([r[2] for r in rows], dtype=np.float32)
        ids = [r[3] for r in rows]
        self.id = None if any(i is None for i in ids) else np.array(ids, dtype=np.float32)
        self._count = len(rows)

    def __len__(self) -> int:
        return self._count


def _create_synthetic_video(path: Path, num_frames: int = 4) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((240, 320, 3), fill_value=(i * 40) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_persistent_track_ids_across_frames() -> None:
    frame_boxes = [
        _FakeTrackedBoxes([([10.0, 20.0, 60.0, 120.0], 0.9, PERSON_CLASS_ID, 7)]),
        _FakeTrackedBoxes([([15.0, 20.0, 65.0, 120.0], 0.88, PERSON_CLASS_ID, 7)]),
    ]
    mock_model = MagicMock()
    mock_model.track.side_effect = [
        [SimpleNamespace(boxes=frame_boxes[0])],
        [SimpleNamespace(boxes=frame_boxes[1])],
    ]

    with patch("ultralytics.YOLO", return_value=mock_model):
        tracker = PersonTracker()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        t1 = tracker.track(frame)
        t2 = tracker.track(frame)

    assert len(t1) == 1 and t1[0].track_id == 7
    assert len(t2) == 1 and t2[0].track_id == 7
    assert t1[0].bottom_center == (35.0, 120.0)


def test_empty_detections_and_missing_track_ids() -> None:
    mock_model = MagicMock()
    mock_model.track.side_effect = [
        [SimpleNamespace(boxes=None)],
        [SimpleNamespace(boxes=_FakeTrackedBoxes([([10.0, 20.0, 60.0, 120.0], 0.9, PERSON_CLASS_ID, None)]))],
    ]

    with patch("ultralytics.YOLO", return_value=mock_model):
        tracker = PersonTracker()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        assert tracker.track(frame) == []
        assert tracker.track(frame) == []


def test_tracking_failure_raises_tracking_error() -> None:
    mock_model = MagicMock()
    mock_model.track.side_effect = RuntimeError("tracker crashed")

    with patch("ultralytics.YOLO", return_value=mock_model):
        tracker = PersonTracker()
        with pytest.raises(TrackingError, match="YOLO tracking failed"):
            tracker.track(np.zeros((240, 320, 3), dtype=np.uint8))


def test_cli_track_flag_validation(tmp_path: Path) -> None:
    video = _create_synthetic_video(tmp_path / "in.mp4", num_frames=2)
    assert cli_main([str(video), "--detect", "--track"]) == 1
    assert cli_main([str(video), "--config", "cfg.json"]) == 1
    assert cli_main([str(video), "--events-out", "ev.json"]) == 1


def test_cli_events_out_protects_source_video(tmp_path: Path) -> None:
    video = _create_synthetic_video(tmp_path / "protected.mp4", num_frames=2)
    original_bytes = video.read_bytes()
    code = cli_main([str(video), "--track", "--events-out", str(video)])
    assert code == 1
    assert video.read_bytes() == original_bytes


def test_tracker_reset_between_jobs(tmp_path: Path) -> None:
    v1 = _create_synthetic_video(tmp_path / "v1.mp4", num_frames=2)
    v2 = _create_synthetic_video(tmp_path / "v2.mp4", num_frames=2)

    mock_model = MagicMock()
    mock_model.predictor = SimpleNamespace(trackers=["active_state"])
    mock_model.track.return_value = [SimpleNamespace(boxes=None)]

    with patch("ultralytics.YOLO", return_value=mock_model):
        tracker = PersonTracker()
        process_video(v1, tmp_path / "out1", tracker=tracker)
        assert mock_model.predictor.trackers == []
        mock_model.predictor.trackers = ["active_state"]
        process_video(v2, tmp_path / "out2", tracker=tracker)
        assert mock_model.predictor.trackers == []


def test_tracker_rejects_fractional_and_negative_ids() -> None:
    bad_boxes = _FakeTrackedBoxes(
        [
            ([10.0, 10.0, 50.0, 50.0], 0.9, PERSON_CLASS_ID, -1),
            ([10.0, 10.0, 50.0, 50.0], 0.9, PERSON_CLASS_ID, 1.5),
            ([10.0, 10.0, 50.0, 50.0], 0.9, 0.5, 2),
        ]
    )
    mock_model = MagicMock()
    mock_model.track.return_value = [SimpleNamespace(boxes=bad_boxes)]

    with patch("ultralytics.YOLO", return_value=mock_model):
        tracker = PersonTracker()
        assert tracker.track(np.zeros((240, 320, 3), dtype=np.uint8)) == []


@pytest.mark.skipif(
    os.environ.get("BORDER_X_RUN_SMOKE_TEST") != "1",
    reason="Manual smoke test with real YOLO/ByteTrack weights (set BORDER_X_RUN_SMOKE_TEST=1 to run).",
)
def test_manual_bytetrack_smoke(tmp_path: Path) -> None:
    video = _create_synthetic_video(tmp_path / "smoke_track.mp4", num_frames=3)
    tracker = PersonTracker(model_name="yolo11n.pt", imgsz=320, device="cpu")
    result = process_video(input_path=video, output_dir=tmp_path / "out", tracker=tracker)
    assert result.output_path.exists()
    assert result.frames_processed == 3
