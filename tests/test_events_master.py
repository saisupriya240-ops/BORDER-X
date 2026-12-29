"""Master Phase 3 stabilization tests: 17 historical scenarios + expanded invariants."""

from __future__ import annotations

import pytest

from border_x.events import AnalyticsConfig, DirectedLine, EventEvaluator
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


def _run_trajectory(
    line: DirectedLine,
    points: list[tuple[int, int]],
    track_id: int = 1,
    gap_after_idx: tuple[int, int] | None = None,
    max_gap: int = 30,
) -> list[tuple[int, str]]:
    evaluator = EventEvaluator(AnalyticsConfig(lines=(line,)), max_observation_gap_frames=max_gap)
    out: list[tuple[int, str]] = []
    frame_num = 0
    for idx, (x, y) in enumerate(points):
        if gap_after_idx is not None and idx == gap_after_idx[0]:
            frame_num += gap_after_idx[1]
        else:
            frame_num += 1
        for ev in evaluator.evaluate_frame([_person(track_id, x, y)], frame_num, frame_num * 0.1):
            assert ev.geometry_id == line.line_id
            assert ev.track_id == track_id
            assert ev.frame_number == frame_num
            assert ev.timestamp_seconds >= 0.0
            out.append((ev.frame_number, ev.direction or ""))
    return out


@pytest.mark.parametrize(
    ("name", "points", "expected_dirs"),
    [
        ("01_smooth_forward", [(80, 120), (97, 120), (103, 120), (120, 120)], ["positive_to_negative"]),
        ("02_smooth_reverse", [(120, 120), (103, 120), (97, 120), (80, 120)], ["negative_to_positive"]),
        ("03_exact_online_forward", [(80, 120), (97, 120), (100, 120), (103, 120), (120, 120)], ["positive_to_negative"]),
        ("04_exact_online_reverse", [(120, 120), (103, 120), (100, 120), (97, 120), (80, 120)], ["negative_to_positive"]),
        ("05_pause_on_line", [(80, 120), (100, 120), (100, 120), (120, 120)], ["positive_to_negative"]),
        ("06_touch_and_retreat", [(80, 120), (100, 120), (80, 120)], []),
        ("07_touch_retreat_endpoint_bypass", [(80, 180), (100, 180), (97, 190), (97, 210), (103, 210), (120, 210)], []),
        ("08_curved_endpoint_bypass", [(80, 180), (97, 210), (103, 210), (120, 180)], []),
        ("09_genuine_curved_crossing", [(80, 220), (97, 190), (103, 190), (120, 220)], ["positive_to_negative"]),
        ("10_reverse_curved_crossing", [(120, 220), (103, 190), (97, 190), (80, 220)], ["negative_to_positive"]),
        ("11_direction_inconsistency", [(80, 210), (97, 210), (103, 210), (103, 190), (97, 190), (97, 210), (103, 210), (120, 210)], []),
        ("12_jitter", [(80, 120), (97, 120), (103, 120), (97, 120), (103, 120), (97, 120), (80, 120)], []),
        ("13_forward_then_reverse", [(80, 120), (97, 120), (103, 120), (120, 120), (103, 120), (97, 120), (80, 120)], ["positive_to_negative", "negative_to_positive"]),
        ("15_endpoint_only_touch", [(80, 50), (100, 50), (120, 50)], []),
        ("16_infinite_extension_crossing", [(80, 250), (120, 250)], []),
        ("17_stationary_after_crossing", [(80, 120), (120, 120), (120, 120), (120, 120)], ["positive_to_negative"]),
    ],
)
def test_historical_regression_matrix(
    name: str,
    points: list[tuple[int, int]],
    expected_dirs: list[str],
) -> None:
    line = DirectedLine(line_id="gate", start=(100, 50), end=(100, 200), tolerance=5.0)
    events = _run_trajectory(line, points)
    dirs = [d for _, d in events]
    assert dirs == expected_dirs, f"{name} failed: got {dirs}, expected {expected_dirs}"


def test_14_long_observation_gap_during_pending_crossing() -> None:
    line = DirectedLine(line_id="gate", start=(100, 50), end=(100, 200), tolerance=5.0)
    events = _run_trajectory(
        line,
        [(80, 120), (103, 120), (120, 120)],
        gap_after_idx=(2, 10),
        max_gap=5,
    )
    assert events == []


@pytest.mark.parametrize(
    ("line", "points", "expected_count"),
    [
        # Horizontal line
        (DirectedLine("h", (50, 100), (200, 100), 5.0), [(100, 80), (100, 120)], 1),
        # Diagonal line
        (DirectedLine("d", (50, 50), (200, 200), 5.0), [(150, 80), (80, 150)], 1),
        # Collinear motion along segment
        (DirectedLine("col", (100, 50), (100, 200), 5.0), [(100, 70), (100, 120), (100, 170)], 0),
        # Starting inside tolerance band then exiting
        (DirectedLine("start_in", (100, 50), (100, 200), 5.0), [(98, 120), (120, 120)], 0),
        # Large valid coordinates
        (DirectedLine("large", (1000000, 500000), (1000000, 600000), 5.0), [(999900, 550000), (1000100, 550000)], 1),
    ],
)
def test_expanded_geometry_cases(
    line: DirectedLine,
    points: list[tuple[int, int]],
    expected_count: int,
) -> None:
    events = _run_trajectory(line, points)
    assert len(events) == expected_count


def test_geometric_invariants() -> None:
    line = DirectedLine("gate", (100, 50), (100, 200), 5.0)
    rev_line = DirectedLine("gate", (100, 200), (100, 50), 5.0)
    traj = [(80, 120), (97, 120), (103, 120), (120, 120)]

    ev_fwd = _run_trajectory(line, traj)
    ev_rev_line = _run_trajectory(rev_line, traj)
    assert len(ev_fwd) == 1 and len(ev_rev_line) == 1
    assert ev_fwd[0][1] != ev_rev_line[0][1]

    # Translation invariance
    dx, dy = 350, 120
    trans_line = DirectedLine("gate", (100 + dx, 50 + dy), (100 + dx, 200 + dy), 5.0)
    trans_traj = [(x + dx, y + dy) for x, y in traj]
    assert _run_trajectory(trans_line, trans_traj) == ev_fwd

    # Multiple independent tracks
    evaluator = EventEvaluator(AnalyticsConfig(lines=(line,)))
    e1 = evaluator.evaluate_frame([_person(1, 80, 120), _person(2, 120, 120)], 1, 0.0)
    e2 = evaluator.evaluate_frame([_person(1, 120, 120), _person(2, 80, 120)], 2, 0.1)
    assert e1 == []
    assert {(ev.track_id, ev.direction) for ev in e2} == {
        (1, "positive_to_negative"),
        (2, "negative_to_positive"),
    }
