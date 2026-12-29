"""Unit tests for BORDER-X Phase 3 restricted-zone and line-crossing events."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from border_x.events import (
    AnalyticsConfig,
    ConfigError,
    DirectedLine,
    EventEvaluator,
    PolygonZone,
    export_events_json,
    load_analytics_config,
)
from border_x.tracking import TrackedPerson


def _person(track_id: int, cx: int, by: int) -> TrackedPerson:
    return TrackedPerson(
        track_id=track_id,
        x1=cx - 10,
        y1=by - 40,
        x2=cx + 10,
        y2=by,
        confidence=0.9,
    )


def test_invalid_zone_and_line_configs(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="at least 3 vertices"):
        PolygonZone(zone_id="z1", vertices=((0, 0), (10, 10)))

    with pytest.raises(ConfigError, match="collinear"):
        PolygonZone(zone_id="z1", vertices=((0, 0), (10, 10), (20, 20)))

    with pytest.raises(ConfigError, match="distinct"):
        DirectedLine(line_id="l1", start=(5, 5), end=(5, 5))

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_analytics_config(bad_json)


def test_polygon_entry_stay_exit_and_reentry() -> None:
    zone = PolygonZone(zone_id="restricted_a", vertices=((100, 100), (200, 100), (200, 200), (100, 200)))
    evaluator = EventEvaluator(AnalyticsConfig(zones=(zone,)))

    # Frame 1: outside
    assert evaluator.evaluate_frame([_person(1, 50, 150)], 1, 0.0) == []
    # Frame 2: enters zone -> 1 ZONE_ENTRY
    ev2 = evaluator.evaluate_frame([_person(1, 150, 150)], 2, 0.1)
    assert len(ev2) == 1
    assert ev2[0].event_type == "ZONE_ENTRY"
    assert ev2[0].geometry_id == "restricted_a"
    # Frame 3: stays inside -> 0 events (deduplicated)
    assert evaluator.evaluate_frame([_person(1, 160, 160)], 3, 0.2) == []
    # Frame 4: exits zone -> 0 events
    assert evaluator.evaluate_frame([_person(1, 250, 150)], 4, 0.3) == []
    # Frame 5: re-enters zone -> 1 ZONE_ENTRY
    ev5 = evaluator.evaluate_frame([_person(1, 150, 150)], 5, 0.4)
    assert len(ev5) == 1
    assert ev5[0].frame_number == 5


def test_directed_line_crossing_parallel_and_jitter() -> None:
    # Vertical line at x=100 from y=50 to y=200, tolerance=5px
    line = DirectedLine(line_id="gate_1", start=(100, 50), end=(100, 200), tolerance=5.0)
    evaluator = EventEvaluator(AnalyticsConfig(lines=(line,)))

    # Parallel movement on left side (x=80): no crossing
    assert evaluator.evaluate_frame([_person(1, 80, 100)], 1, 0.0) == []
    assert evaluator.evaluate_frame([_person(1, 80, 150)], 2, 0.1) == []

    # Jitter inside tolerance band (x=97, x=103, x=98): no crossing emitted yet
    assert evaluator.evaluate_frame([_person(1, 97, 150)], 3, 0.2) == []
    assert evaluator.evaluate_frame([_person(1, 103, 150)], 4, 0.3) == []
    assert evaluator.evaluate_frame([_person(1, 98, 150)], 5, 0.4) == []

    # Clear crossing to right side (x=120): emits 1 LINE_CROSSING
    ev6 = evaluator.evaluate_frame([_person(1, 120, 150)], 6, 0.5)
    assert len(ev6) == 1
    assert ev6[0].event_type == "LINE_CROSSING"
    assert ev6[0].geometry_id == "gate_1"
    assert ev6[0].direction is not None


def test_evaluator_state_resets_per_job_and_json_export(tmp_path: Path) -> None:
    zone = PolygonZone(zone_id="z1", vertices=((0, 0), (100, 0), (100, 100), (0, 100)))
    cfg = AnalyticsConfig(zones=(zone,))

    eval1 = EventEvaluator(cfg)
    ev1 = eval1.evaluate_frame([_person(1, 50, 50)], 1, 0.0)
    assert len(ev1) == 1

    # New job evaluator with same track_id=1 must emit entry again
    eval2 = EventEvaluator(cfg)
    ev2 = eval2.evaluate_frame([_person(1, 50, 50)], 1, 0.0)
    assert len(ev2) == 1

    out_json = export_events_json(ev2, tmp_path / "events.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == 1
    assert loaded[0]["event_type"] == "ZONE_ENTRY"


def test_smooth_line_crossing_through_tolerance_band_and_reverse() -> None:
    line = DirectedLine(line_id="gate_1", start=(100, 50), end=(100, 200), tolerance=5.0)
    evaluator = EventEvaluator(AnalyticsConfig(lines=(line,)))

    # Smooth forward crossing: 80 -> 97 -> 103 -> 120
    assert evaluator.evaluate_frame([_person(1, 80, 120)], 1, 0.0) == []
    assert evaluator.evaluate_frame([_person(1, 97, 120)], 2, 0.1) == []
    assert evaluator.evaluate_frame([_person(1, 103, 120)], 3, 0.2) == []
    ev_fwd = evaluator.evaluate_frame([_person(1, 120, 120)], 4, 0.3)
    assert len(ev_fwd) == 1
    assert ev_fwd[0].direction == "positive_to_negative"

    # Reverse crossing: 120 -> 103 -> 97 -> 80
    assert evaluator.evaluate_frame([_person(1, 103, 120)], 5, 0.4) == []
    assert evaluator.evaluate_frame([_person(1, 97, 120)], 6, 0.5) == []
    ev_rev = evaluator.evaluate_frame([_person(1, 80, 120)], 7, 0.6)
    assert len(ev_rev) == 1
    assert ev_rev[0].direction == "negative_to_positive"

    # Movement around endpoint (y=250 > 200) must not trigger
    assert evaluator.evaluate_frame([_person(1, 80, 250)], 8, 0.7) == []
    assert evaluator.evaluate_frame([_person(1, 120, 250)], 9, 0.8) == []


def test_duplicate_geometry_ids_and_self_intersecting_polygon(tmp_path: Path) -> None:
    dup_cfg = tmp_path / "dup.json"
    dup_cfg.write_text(
        json.dumps(
            {
                "zones": [
                    {"id": "dup_1", "vertices": [[0, 0], [10, 0], [10, 10]]},
                ],
                "lines": [
                    {"id": "dup_1", "start": [0, 0], "end": [10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Duplicate geometry ID: 'dup_1'"):
        load_analytics_config(dup_cfg)

    with pytest.raises(ConfigError, match="self-intersecting"):
        PolygonZone(zone_id="bowtie", vertices=((0, 0), (100, 100), (100, 0), (0, 50)))

    with pytest.raises(ConfigError, match="repeated vertices"):
        PolygonZone(zone_id="rep", vertices=((0, 0), (10, 0), (10, 0), (0, 10)))

    bad_types_cfg = tmp_path / "bad_types.json"
    bad_types_cfg.write_text(
        json.dumps({"zones": [{"id": "z1", "vertices": [[True, 0], [10, 0], [10, 10]]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="integer"):
        load_analytics_config(bad_types_cfg)


def test_observation_gap_resets_crossing_history() -> None:
    line = DirectedLine(line_id="gate", start=(100, 0), end=(100, 200), tolerance=0.0)
    evaluator = EventEvaluator(AnalyticsConfig(lines=(line,)), max_observation_gap_frames=5)

    # Short gap (3 frames): crossing still detected
    assert evaluator.evaluate_frame([_person(1, 80, 100)], 1, 0.0) == []
    ev_short = evaluator.evaluate_frame([_person(1, 120, 100)], 4, 0.3)
    assert len(ev_short) == 1

    # Long gap (10 frames > 5): history reset, no crossing inferred
    ev_long = evaluator.evaluate_frame([_person(1, 80, 100)], 15, 1.4)
    assert ev_long == []


def test_events_export_safety_and_oserror(tmp_path: Path) -> None:
    from border_x.events import EventExportError, validate_events_export_path

    src = tmp_path / "video.mp4"
    src.write_bytes(b"source-bytes")
    with pytest.raises(EventExportError, match="protected file"):
        validate_events_export_path(src, [src])
    assert src.read_bytes() == b"source-bytes"


def test_endpoint_bypass_vs_genuine_curved_crossing() -> None:
    line = DirectedLine(line_id="gate", start=(100, 50), end=(100, 200), tolerance=5.0)

    # A. Endpoint bypass: (80,180) -> (97,210) -> (103,210) -> (120,180) => 0 crossings
    eval_bypass = EventEvaluator(AnalyticsConfig(lines=(line,)))
    bypass_pts = [(80, 180), (97, 210), (103, 210), (120, 180)]
    bypass_events = []
    for idx, (x, y) in enumerate(bypass_pts, start=1):
        bypass_events.extend(eval_bypass.evaluate_frame([_person(1, x, y)], idx, idx * 0.1))
    assert bypass_events == []

    # B. Genuine curved crossing: (80,220) -> (97,190) -> (103,190) -> (120,220) => 1 crossing
    eval_curved = EventEvaluator(AnalyticsConfig(lines=(line,)))
    curved_pts = [(80, 220), (97, 190), (103, 190), (120, 220)]
    curved_events = []
    for idx, (x, y) in enumerate(curved_pts, start=1):
        curved_events.extend(eval_curved.evaluate_frame([_person(1, x, y)], idx, idx * 0.1))
    assert len(curved_events) == 1
    assert curved_events[0].event_type == "LINE_CROSSING"


@pytest.mark.parametrize(
    "bad_coord",
    [2147483648, -2147483649, None, True, 12.5],
)
def test_numeric_config_rejects_invalid_coordinates(tmp_path: Path, bad_coord: object) -> None:
    cfg = tmp_path / "bad_coord.json"
    cfg.write_text(
        json.dumps({"zones": [{"id": "z1", "vertices": [[bad_coord, 0], [10, 0], [10, 10]]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_analytics_config(cfg)


def test_numeric_config_rejects_oversized_tolerance_and_accepts_int32_bounds(tmp_path: Path) -> None:
    bad_tol_cfg = tmp_path / "bad_tol.json"
    bad_tol_cfg.write_text(
        json.dumps({"lines": [{"id": "l1", "start": [0, 0], "end": [10, 10], "tolerance": 10**400}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="tolerance"):
        load_analytics_config(bad_tol_cfg)

    valid_bounds_cfg = tmp_path / "valid_bounds.json"
    valid_bounds_cfg.write_text(
        json.dumps(
            {
                "lines": [
                    {
                        "id": "l_bounds",
                        "start": [-2147483648, 0],
                        "end": [2147483647, 0],
                        "tolerance": 0.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_analytics_config(valid_bounds_cfg)
    assert loaded.lines[0].start == (-2147483648, 0)
    assert loaded.lines[0].end == (2147483647, 0)


@pytest.mark.parametrize(
    ("name", "points", "expected"),
    [
        (
            "A_touch_retreat_endpoint_bypass",
            [(80, 180), (100, 180), (97, 190), (97, 210), (103, 210), (120, 210)],
            [],
        ),
        (
            "B_direction_consistency_no_false_pos_to_neg",
            [(80, 210), (97, 210), (103, 210), (103, 190), (97, 190), (97, 210), (103, 210), (120, 210)],
            [],
        ),
        (
            "C_smooth_forward_crossing",
            [(80, 100), (97, 100), (103, 100), (120, 100)],
            [(4, "positive_to_negative")],
        ),
        (
            "D_smooth_reverse_crossing",
            [(120, 100), (103, 100), (97, 100), (80, 100)],
            [(4, "negative_to_positive")],
        ),
        (
            "E_curved_legitimate_crossing",
            [(80, 220), (97, 190), (103, 190), (120, 220)],
            [(4, "positive_to_negative")],
        ),
        (
            "F_curved_endpoint_bypass",
            [(80, 180), (97, 210), (103, 210), (120, 180)],
            [],
        ),
        (
            "G_jitter_touch_and_retreat",
            [(80, 100), (100, 100), (97, 100), (100, 100), (80, 100)],
            [],
        ),
        (
            "H_crossing_followed_by_reverse",
            [(80, 100), (97, 100), (103, 100), (120, 100), (103, 100), (97, 100), (80, 100)],
            [(4, "positive_to_negative"), (7, "negative_to_positive")],
        ),
    ],
)
def test_directed_crossing_trajectories(
    name: str,
    points: list[tuple[int, int]],
    expected: list[tuple[int, str]],
) -> None:
    line = DirectedLine(line_id="gate", start=(100, 50), end=(100, 200), tolerance=5.0)
    evaluator = EventEvaluator(AnalyticsConfig(lines=(line,)))

    actual: list[tuple[int, str]] = []
    for frame_num, (x, y) in enumerate(points, start=1):
        for ev in evaluator.evaluate_frame([_person(1, x, y)], frame_num, frame_num * 0.1):
            actual.append((ev.frame_number, ev.direction or ""))

    assert actual == expected, f"Trajectory {name} failed: got {actual}, expected {expected}"
