"""Unit and smoke tests for BORDER-X Phase 2 YOLO person detection."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from border_x.cli import main as cli_main
from border_x.detection import (
    PERSON_CLASS_ID,
    Detection,
    PersonDetector,
    clamp_bbox,
    draw_detections,
)
from border_x.video_processor import process_video


class _FakeBoxes:
    """Minimal mock matching Ultralytics Boxes attributes."""

    def __init__(self, rows: list[tuple[list[float], float, int]]) -> None:
        self.xyxy = np.array([r[0] for r in rows], dtype=np.float32)
        self.conf = np.array([r[1] for r in rows], dtype=np.float32)
        self.cls = np.array([r[2] for r in rows], dtype=np.float32)
        self._count = len(rows)

    def __len__(self) -> int:
        return self._count


def _make_fake_boxes(rows: list[tuple[list[float], float, int]]) -> _FakeBoxes:
    return _FakeBoxes(rows)


def _create_synthetic_video(
    path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 15.0,
    num_frames: int = 5,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 30) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_clamp_bbox_clamps_and_rejects_degenerate() -> None:
    assert clamp_bbox(-10.4, -5.2, 400.9, 300.1, 320, 240) == (0, 0, 319, 239)
    assert clamp_bbox(100, 100, 100, 150, 320, 240) is None
    assert clamp_bbox(350, 10, 400, 50, 320, 240) is None


def test_invalid_detector_configuration() -> None:
    with pytest.raises(ValueError, match="confidence"):
        PersonDetector(confidence=0.0)
    with pytest.raises(ValueError, match="confidence"):
        PersonDetector(confidence=1.5)
    with pytest.raises(ValueError, match="imgsz"):
        PersonDetector(imgsz=0)
    with pytest.raises(ValueError, match="model_name"):
        PersonDetector(model_name="   ")
    with pytest.raises(ValueError, match="device"):
        PersonDetector(device="")


def test_detect_zero_detections() -> None:
    mock_model = MagicMock()
    mock_model.predict.return_value = [SimpleNamespace(boxes=None)]

    with patch("ultralytics.YOLO", return_value=mock_model):
        detector = PersonDetector(confidence=0.25)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        assert detector.detect(frame) == []


def test_detect_multiple_and_confidence_filtering() -> None:
    fake_boxes = _make_fake_boxes(
        [
            ([-5.0, 10.0, 100.0, 200.0], 0.85, PERSON_CLASS_ID),
            ([120.0, 20.0, 220.0, 210.0], 0.55, PERSON_CLASS_ID),
            ([10.0, 10.0, 50.0, 50.0], 0.20, PERSON_CLASS_ID),  # below threshold
            ([10.0, 10.0, 50.0, 50.0], 0.95, 2),  # non-person class
        ]
    )
    mock_model = MagicMock()
    mock_model.predict.return_value = [SimpleNamespace(boxes=fake_boxes)]

    with patch("ultralytics.YOLO", return_value=mock_model):
        detector = PersonDetector(confidence=0.30)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detections = detector.detect(frame)

    assert len(detections) == 2
    assert detections[0] == Detection(x1=0, y1=10, x2=100, y2=200, confidence=pytest.approx(0.85, abs=1e-5))
    assert detections[1] == Detection(x1=120, y1=20, x2=220, y2=210, confidence=pytest.approx(0.55, abs=1e-5))


def test_draw_detections_modifies_frame() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = [Detection(x1=20, y1=30, x2=120, y2=180, confidence=0.91)]
    out = draw_detections(frame, dets)
    assert out.shape == frame.shape
    assert np.any(out != frame)


def test_cli_detection_mode_and_invalid_args(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "det_cli.mp4", num_frames=4)
    output_dir = tmp_path / "out"

    mock_detector = MagicMock(spec=PersonDetector)
    mock_detector.detect.return_value = [Detection(x1=10, y1=10, x2=60, y2=120, confidence=0.8)]

    with patch("border_x.cli.PersonDetector", return_value=mock_detector) as cls_mock:
        code = cli_main(
            [
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--detect",
                "--confidence",
                "0.4",
                "--imgsz",
                "320",
                "--device",
                "cpu",
            ]
        )

    assert code == 0
    cls_mock.assert_called_once_with(
        model_name="yolo11n.pt",
        confidence=0.4,
        imgsz=320,
        device="cpu",
    )
    assert mock_detector.detect.call_count == 4
    assert (output_dir / "det_cli_processed.mp4").exists()

    bad_code = cli_main([str(input_path), "--detect", "--confidence", "1.5"])
    assert bad_code == 1


@pytest.mark.parametrize("bad_conf", [float("nan"), float("inf"), float("-inf"), -0.1, 0.0, 1.01])
def test_invalid_confidence_values(bad_conf: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        PersonDetector(confidence=bad_conf)


@pytest.mark.parametrize(
    "coords",
    [
        (float("nan"), 10.0, 50.0, 50.0),
        (10.0, float("inf"), 50.0, 50.0),
        (10.0, 10.0, float("-inf"), 50.0),
    ],
)
def test_clamp_bbox_rejects_non_finite(coords: tuple[float, float, float, float]) -> None:
    assert clamp_bbox(*coords, frame_width=320, frame_height=240) is None


def test_yolo_inference_failure_raises_detection_error(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "fail.mp4", num_frames=2)
    mock_model = MagicMock()
    mock_model.predict.side_effect = RuntimeError("mocked inference crash")

    with patch("ultralytics.YOLO", return_value=mock_model):
        detector = PersonDetector(model_name="yolo11n.pt")
        from border_x.detection import DetectionError

        with pytest.raises(DetectionError, match="YOLO inference failed"):
            process_video(input_path=input_path, output_dir=tmp_path / "out", detector=detector)


def test_detect_ignores_invalid_model_returned_confidences() -> None:
    fake_boxes = _make_fake_boxes(
        [
            ([10.0, 10.0, 50.0, 50.0], float("nan"), PERSON_CLASS_ID),
            ([10.0, 10.0, 50.0, 50.0], float("inf"), PERSON_CLASS_ID),
            ([10.0, 10.0, 50.0, 50.0], -0.2, PERSON_CLASS_ID),
            ([10.0, 10.0, 50.0, 50.0], 1.5, PERSON_CLASS_ID),
            ([20.0, 20.0, 80.0, 120.0], 0.85, PERSON_CLASS_ID),
        ]
    )
    mock_model = MagicMock()
    mock_model.predict.return_value = [SimpleNamespace(boxes=fake_boxes)]

    with patch("ultralytics.YOLO", return_value=mock_model):
        detector = PersonDetector(confidence=0.25)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detections = detector.detect(frame)

    assert len(detections) == 1
    assert detections[0].confidence == pytest.approx(0.85, abs=1e-5)


@pytest.mark.skipif(
    os.environ.get("BORDER_X_RUN_SMOKE_TEST") != "1",
    reason="Manual smoke test with real YOLO weights (set BORDER_X_RUN_SMOKE_TEST=1 to run).",
)
def test_manual_yolo_smoke(tmp_path: Path) -> None:
    input_path = _create_synthetic_video(tmp_path / "smoke.mp4", num_frames=3)
    detector = PersonDetector(model_name="yolo11n.pt", confidence=0.25, imgsz=320, device="cpu")
    result = process_video(input_path=input_path, output_dir=tmp_path / "out", detector=detector)
    assert result.output_path.exists()
    assert result.frames_processed == 3
