"""Unit and integration tests for BORDER-X Phase 4 incident scoring and deduplication."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from border_x.cli import main as cli_main
from border_x.events import Event
from border_x.incidents import (
    IncidentConfigError,
    IncidentEvaluationError,
    IncidentExportContext,
    IncidentExportError,
    IncidentRuleEngine,
    IncidentRulesConfig,
    clamp_score,
    export_incidents_json,
    load_incident_rules,
    severity_for_score,
    validate_incidents_export_path,
)
from border_x.tracking import TrackedPerson
from border_x.video_processor import process_video


def _ev(
    event_type: str = "ZONE_ENTRY",
    track_id: int = 1,
    frame: int = 10,
    ts: float = 1.0,
    geom: str = "restricted_a",
    direction: str | None = None,
) -> Event:
    return Event(
        event_type=event_type,
        track_id=track_id,
        frame_number=frame,
        timestamp_seconds=ts,
        geometry_id=geom,
        direction=direction,
        confidence=0.9,
        bbox=(10, 10, 50, 90),
    )


def _create_synthetic_video(path: Path, num_frames: int = 4) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            writer.write(np.full((240, 320, 3), fill_value=(i * 40) % 255, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_zone_entry_and_line_crossing_default_scoring() -> None:
    engine = IncidentRuleEngine()
    incidents = engine.evaluate_events(
        [
            _ev("ZONE_ENTRY", track_id=1, frame=5, ts=0.5, geom="zone_1"),
            _ev("LINE_CROSSING", track_id=2, frame=8, ts=0.8, geom="line_1", direction="positive_to_negative"),
        ],
        source_video="cam1.mp4",
    )
    assert len(incidents) == 2
    assert incidents[0].priority_score == 60
    assert incidents[0].severity == "HIGH"
    assert "RULE_ZONE_ENTRY_BASE" in incidents[0].triggered_rule_ids
    assert incidents[1].priority_score == 45
    assert incidents[1].severity == "MEDIUM"
    assert "RULE_LINE_CROSSING_BASE" in incidents[1].triggered_rule_ids


def test_score_clamping_and_all_severity_boundaries() -> None:
    assert clamp_score(-10) == 0
    assert clamp_score(150) == 100
    assert severity_for_score(0) == "LOW"
    assert severity_for_score(24) == "LOW"
    assert severity_for_score(25) == "MEDIUM"
    assert severity_for_score(49) == "MEDIUM"
    assert severity_for_score(50) == "HIGH"
    assert severity_for_score(74) == "HIGH"
    assert severity_for_score(75) == "CRITICAL"
    assert severity_for_score(100) == "CRITICAL"


def test_geometry_adjustment_and_explanation() -> None:
    cfg = IncidentRulesConfig(
        base_scores={"ZONE_ENTRY": 60, "LINE_CROSSING": 45},
        geometry_adjustments={"vault": 50, "low_zone": -100},
    )
    engine = IncidentRuleEngine(cfg)
    incs = engine.evaluate_events(
        [
            _ev("ZONE_ENTRY", track_id=1, geom="vault"),
            _ev("ZONE_ENTRY", track_id=2, geom="low_zone"),
        ],
        source_video="cam1.mp4",
    )
    assert incs[0].priority_score == 100
    assert incs[0].severity == "CRITICAL"
    assert "RULE_GEOM_ADJ_vault" in incs[0].triggered_rule_ids
    assert "vault" in incs[0].explanation
    assert incs[1].priority_score == 0
    assert incs[1].severity == "LOW"


def test_invalid_rule_config_and_unknown_event_type(tmp_path: Path) -> None:
    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(json.dumps({"unknown_key": 1}), encoding="utf-8")
    with pytest.raises(IncidentConfigError, match="Unknown incident rule configuration keys"):
        load_incident_rules(bad_key)

    bad_score = tmp_path / "bad_score.json"
    bad_score.write_text(json.dumps({"base_scores": {"ZONE_ENTRY": True}}), encoding="utf-8")
    with pytest.raises(IncidentConfigError, match="integer"):
        load_incident_rules(bad_score)

    engine = IncidentRuleEngine()
    with pytest.raises(IncidentEvaluationError, match="Unknown event type"):
        engine.evaluate_events([_ev(event_type="LOITERING")], source_video="cam1.mp4")


def test_deduplication_window_boundaries_and_separation() -> None:
    cfg = IncidentRulesConfig(
        base_scores={"ZONE_ENTRY": 60, "LINE_CROSSING": 45},
        geometry_adjustments={},
        dedup_window_seconds=5.0,
        max_evidence_refs=2,
    )
    engine = IncidentRuleEngine(cfg)

    events = [
        _ev("ZONE_ENTRY", track_id=1, frame=10, ts=1.0, geom="z1"),
        _ev("ZONE_ENTRY", track_id=2, frame=10, ts=1.0, geom="z1"),  # different track
        _ev("ZONE_ENTRY", track_id=1, frame=10, ts=1.0, geom="z2"),  # different geometry
        _ev("LINE_CROSSING", track_id=1, frame=12, ts=1.2, geom="l1", direction="positive_to_negative"),
        _ev("LINE_CROSSING", track_id=1, frame=15, ts=1.5, geom="l1", direction="negative_to_positive"),  # opposite dir
        _ev("ZONE_ENTRY", track_id=1, frame=30, ts=6.0, geom="z1"),  # exact boundary (6.0 - 1.0 == 5.0) -> merge
        _ev("ZONE_ENTRY", track_id=1, frame=40, ts=7.0, geom="z1"),  # within 5.0 of 6.0 -> merge (capped refs=2)
        _ev("ZONE_ENTRY", track_id=1, frame=100, ts=12.1, geom="z1"),  # > 5.0 after 7.0 -> new incident
    ]
    incs = engine.evaluate_events(events, source_video="cam1.mp4", job_id="job1")
    assert len(incs) == 6
    assert incs[0].observation_count == 3
    assert incs[0].first_frame == 10
    assert incs[0].latest_frame == 40
    assert len(incs[0].evidence_refs) == 2  # bounded by max_evidence_refs

    # Separate video jobs do not merge
    incs_job2 = engine.evaluate_events([events[0]], source_video="cam1.mp4", job_id="job2")
    assert len(incs_job2) == 1


def test_incidents_json_export_and_protections(tmp_path: Path) -> None:
    engine = IncidentRuleEngine()
    incs = engine.evaluate_events([_ev()], source_video="v.mp4")
    ctx = IncidentExportContext(source_video="v.mp4")
    out_json = export_incidents_json(incs, tmp_path / "incidents.json", context=ctx)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == 1
    assert loaded[0]["status"] == "OPEN"
    assert loaded[0]["priority_score"] == 60

    protected = tmp_path / "events.json"
    protected.write_text("[]", encoding="utf-8")
    with pytest.raises(IncidentExportError, match="protected file"):
        validate_incidents_export_path(protected, [protected])

    with patch("border_x.incidents.os.replace", side_effect=PermissionError("denied")):
        with pytest.raises(IncidentExportError, match="Failed to write incidents JSON"):
            export_incidents_json(incs, tmp_path / "fail.json", context=ctx)


def test_end_to_end_pipeline_and_cli_with_incidents(tmp_path: Path) -> None:
    video = _create_synthetic_video(tmp_path / "e2e.mp4", num_frames=3)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps({"zones": [{"id": "z1", "vertices": [[0, 0], [300, 0], [300, 200], [0, 200]]}]}),
        encoding="utf-8",
    )
    inc_out = tmp_path / "incidents.json"
    ev_out = tmp_path / "events.json"

    mock_tracker = MagicMock()
    mock_tracker.track.return_value = [
        TrackedPerson(track_id=1, x1=50, y1=50, x2=100, y2=150, confidence=0.9)
    ]

    with patch("border_x.cli.PersonTracker", return_value=mock_tracker):
        code = cli_main(
            [
                str(video),
                "--output-dir",
                str(tmp_path / "out"),
                "--track",
                "--config",
                str(cfg_path),
                "--events-out",
                str(ev_out),
                "--incidents-out",
                str(inc_out),
            ]
        )

    assert code == 0
    assert inc_out.exists()
    incs = json.loads(inc_out.read_text(encoding="utf-8"))
    assert len(incs) == 1
    assert incs[0]["event_type"] == "ZONE_ENTRY"
    assert incs[0]["severity"] == "HIGH"

    # Incompatible flag check
    assert cli_main([str(video), "--incidents"]) == 1


def test_bx_p4_01_direct_export_protects_source_video(tmp_path: Path) -> None:
    src = tmp_path / "source.mp4"
    src.write_bytes(b"original-video-bytes")
    cfg = tmp_path / "config.json"
    cfg.write_bytes(b'{"zones":[]}')
    rules = tmp_path / "rules.json"
    rules.write_bytes(b'{"dedup_window_seconds":10}')
    ev_json = tmp_path / "events.json"
    ev_json.write_bytes(b"[]")

    ctx = IncidentExportContext(
        source_video=src,
        analytics_config=cfg,
        rules_config=rules,
        events_json=ev_json,
    )

    # Even when incidents=[], all context-protected files are protected
    for target, expected_bytes in [
        (src, b"original-video-bytes"),
        (cfg, b'{"zones":[]}'),
        (rules, b'{"dedup_window_seconds":10}'),
        (ev_json, b"[]"),
    ]:
        with pytest.raises(IncidentExportError, match="protected file"):
            export_incidents_json([], target, context=ctx)
        assert target.read_bytes() == expected_bytes

    # Empty incident report exports safely to a new destination
    safe_out = tmp_path / "empty_incidents.json"
    export_incidents_json([], safe_out, context=ctx)
    assert json.loads(safe_out.read_text(encoding="utf-8")) == []

    # Silent overwrite of existing unrelated file is rejected when allow_overwrite=False
    with pytest.raises(IncidentExportError, match="already exists"):
        export_incidents_json([], safe_out, context=ctx)


def test_bx_p4_01b_incomplete_overwrite_context_rejected(tmp_path: Path) -> None:
    target = tmp_path / "inc.json"
    with pytest.raises(IncidentExportError, match="processed_video"):
        IncidentExportContext(source_video=tmp_path / "src.mp4", allow_overwrite=True, authorized_target=target)
    with pytest.raises(IncidentExportError, match="authorized_target"):
        IncidentExportContext(
            source_video=tmp_path / "src.mp4",
            processed_video=tmp_path / "out.mp4",
            allow_overwrite=True,
        )

    # Authorized replacement of matching target succeeds
    ctx = IncidentExportContext(
        source_video=tmp_path / "src.mp4",
        processed_video=tmp_path / "out.mp4",
        allow_overwrite=True,
        authorized_target=target,
    )
    export_incidents_json([], target, context=ctx)
    export_incidents_json([], target, context=ctx)
    assert json.loads(target.read_text(encoding="utf-8")) == []


def test_bx_p4_07_concurrent_no_overwrite_race(tmp_path: Path) -> None:
    import threading

    target = tmp_path / "race_incidents.json"
    ctx = IncidentExportContext(source_video=tmp_path / "src.mp4", allow_overwrite=False)
    barrier = threading.Barrier(2)
    results: list[str] = []
    errors: list[Exception] = []

    def _worker(tag: str) -> None:
        barrier.wait()
        try:
            export_incidents_json([], target, context=ctx)
            results.append(tag)
        except IncidentExportError as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("t1",))
    t2 = threading.Thread(target=_worker, args=("t2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(results) == 1
    assert len(errors) == 1
    assert target.exists()
    # No leftover temp files
    leftovers = list(tmp_path.glob(".border_x_incidents_*.tmp"))
    assert leftovers == []


def test_bx_p4_02_out_of_order_chronology_rejected() -> None:
    engine = IncidentRuleEngine()
    with pytest.raises(IncidentEvaluationError, match="Out-of-order"):
        engine.evaluate_events(
            [_ev(frame=10, ts=100.0), _ev(frame=11, ts=1.0)],
            source_video="cam.mp4",
        )
    with pytest.raises(IncidentEvaluationError, match="Out-of-order"):
        engine.evaluate_events(
            [_ev(frame=10, ts=1.0), _ev(frame=5, ts=1.0)],
            source_video="cam.mp4",
        )
    # Equal timestamps and increasing frames are valid
    incs = engine.evaluate_events(
        [_ev(frame=10, ts=1.0), _ev(frame=11, ts=1.0)],
        source_video="cam.mp4",
    )
    assert len(incs) == 1


def test_bx_p4_03_unique_job_id_per_run() -> None:
    engine = IncidentRuleEngine()
    incs1 = engine.evaluate_events([_ev()], source_video="cam.mp4")
    incs2 = engine.evaluate_events([_ev()], source_video="cam.mp4")
    assert incs1[0].job_id != incs2[0].job_id
    assert incs1[0].to_dict()["job_id"] == incs1[0].job_id


def test_bx_p4_04_decimal_dedup_boundaries() -> None:
    eng1 = IncidentRuleEngine(
        IncidentRulesConfig(
            base_scores={"ZONE_ENTRY": 60, "LINE_CROSSING": 45},
            geometry_adjustments={},
            dedup_window_seconds=10.0,
        )
    )
    assert len(eng1.evaluate_events([_ev(frame=1, ts=6.1), _ev(frame=2, ts=16.1)], "v.mp4")) == 1

    eng2 = IncidentRuleEngine(
        IncidentRulesConfig(
            base_scores={"ZONE_ENTRY": 60, "LINE_CROSSING": 45},
            geometry_adjustments={},
            dedup_window_seconds=0.1,
        )
    )
    assert len(eng2.evaluate_events([_ev(frame=1, ts=0.3), _ev(frame=2, ts=0.4)], "v.mp4")) == 1
    assert len(eng2.evaluate_events([_ev(frame=1, ts=0.3), _ev(frame=2, ts=0.4001)], "v.mp4")) == 2


@pytest.mark.parametrize("bad_dw", [True, "10", None, float("nan"), float("inf"), -0.1, 10**400])
def test_bx_p4_05_invalid_dedup_window_rejected(bad_dw: object) -> None:
    with pytest.raises(IncidentConfigError):
        IncidentRulesConfig(
            base_scores={"ZONE_ENTRY": 60, "LINE_CROSSING": 45},
            geometry_adjustments={},
            dedup_window_seconds=bad_dw,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_event",
    [
        _ev(ts=float("nan")),
        _ev(ts=float("inf")),
        _ev(ts=-1.0),
        _ev(track_id=-1),
        _ev(track_id=True),  # type: ignore[arg-type]
        _ev(frame=0),
        _ev(geom=""),
        _ev(ts=10**400),  # type: ignore[arg-type]
        _ev("LINE_CROSSING", direction=None),
        _ev("LINE_CROSSING", direction="left_to_right"),
        _ev("LINE_CROSSING", direction=["bad"]),  # type: ignore[arg-type]
        _ev("ZONE_ENTRY", direction="positive_to_negative"),
    ],
)
def test_bx_p4_06_invalid_event_values_rejected(bad_event: Event) -> None:
    engine = IncidentRuleEngine()
    with pytest.raises(IncidentEvaluationError):
        engine.evaluate_events([bad_event], source_video="v.mp4")
