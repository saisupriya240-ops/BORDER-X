"""Geometric restricted-zone and directional line-crossing event detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import cv2
import numpy as np

from border_x.tracking import TrackedPerson

DEFAULT_MAX_OBSERVATION_GAP_FRAMES = 30
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


class ConfigError(ValueError):
    """Raised when analytics geometry configuration is invalid."""


class EventExportError(RuntimeError):
    """Raised when event JSON validation or export fails."""


def _parse_int_coord(value: Any, context: str) -> int:
    """Validate and convert a JSON coordinate to signed 32-bit int."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{context} coordinate must be an integer, got {type(value).__name__}.")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ConfigError(f"{context} coordinate must be a finite integer, got {value}.")
    coord = int(value)
    if not (INT32_MIN <= coord <= INT32_MAX):
        raise ConfigError(
            f"{context} coordinate {coord} is outside signed 32-bit range [{INT32_MIN}, {INT32_MAX}]."
        )
    return coord


def _raw_signed_cross(
    p: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> float:
    """Return signed 2D cross product (q2 - q1) x (p - q1)."""
    return (q2[0] - q1[0]) * (p[1] - q1[1]) - (q2[1] - q1[1]) * (p[0] - q1[0])


def _point_on_segment_interior(
    p: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if p lies strictly in the interior of finite segment q1-q2."""
    if _raw_signed_cross(p, q1, q2) != 0.0:
        return False
    dx = float(q2[0] - q1[0])
    dy = float(q2[1] - q1[1])
    dot1 = (p[0] - q1[0]) * dx + (p[1] - q1[1]) * dy
    len_sq = dx * dx + dy * dy
    return 0.0 < dot1 < len_sq


def _segment_proper_interior_traversal(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> int:
    """Return +1 (neg->pos) or -1 (pos->neg) if p1->p2 properly crosses interior of q1-q2, else 0."""
    s1 = _raw_signed_cross(p1, q1, q2)
    s2 = _raw_signed_cross(p2, q1, q2)
    if s1 == 0.0 or s2 == 0.0 or (s1 > 0.0 and s2 > 0.0) or (s1 < 0.0 and s2 < 0.0):
        return 0

    # Compute intersection parameter t along q1->q2; require strictly interior 0 < t < 1.
    rx = p2[0] - p1[0]
    ry = p2[1] - p1[1]
    sx = float(q2[0] - q1[0])
    sy = float(q2[1] - q1[1])
    denom = rx * sy - ry * sx
    if denom == 0.0:
        return 0

    qpx = q1[0] - p1[0]
    qpy = q1[1] - p1[1]
    u = (qpx * sy - qpy * sx) / denom
    t = (qpx * ry - qpy * rx) / denom
    if not (0.0 <= u <= 1.0 and 0.0 < t < 1.0):
        return 0

    return 1 if (s1 < 0.0 and s2 > 0.0) else -1


def _segments_strictly_intersect(
    p1: tuple[int, int],
    p2: tuple[int, int],
    q1: tuple[int, int],
    q2: tuple[int, int],
) -> bool:
    """Return True if two non-adjacent polygon edges intersect."""
    def _orient(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> int:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_seg(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> bool:
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)

    if (o1 > 0 > o2 or o1 < 0 < o2) and (o3 > 0 > o4 or o3 < 0 < o4):
        return True
    if o1 == 0 and _on_seg(p1, p2, q1):
        return True
    if o2 == 0 and _on_seg(p1, p2, q2):
        return True
    if o3 == 0 and _on_seg(q1, q2, p1):
        return True
    if o4 == 0 and _on_seg(q1, q2, p2):
        return True
    return False


@dataclass(frozen=True)
class PolygonZone:
    """Closed polygon restricted zone defined in pixel coordinates."""

    zone_id: str
    vertices: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.zone_id or not self.zone_id.strip():
            raise ConfigError("zone_id must be a non-empty string.")
        if len(self.vertices) < 3:
            raise ConfigError(f"Zone '{self.zone_id}' must have at least 3 vertices.")
        for vx, vy in self.vertices:
            if not (math.isfinite(vx) and math.isfinite(vy)):
                raise ConfigError(f"Zone '{self.zone_id}' contains non-finite vertex.")

        if len(set(self.vertices)) != len(self.vertices):
            raise ConfigError(f"Zone '{self.zone_id}' contains repeated vertices.")

        area2 = 0
        n = len(self.vertices)
        for i in range(n):
            x1, y1 = self.vertices[i]
            x2, y2 = self.vertices[(i + 1) % n]
            area2 += x1 * y2 - x2 * y1
        if abs(area2) == 0:
            raise ConfigError(f"Zone '{self.zone_id}' vertices are collinear (zero area).")

        # Reject self-intersecting polygons by checking non-adjacent edges.
        for i in range(n):
            a1 = self.vertices[i]
            a2 = self.vertices[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                b1 = self.vertices[j]
                b2 = self.vertices[(j + 1) % n]
                if _segments_strictly_intersect(a1, a2, b1, b2):
                    raise ConfigError(f"Zone '{self.zone_id}' is self-intersecting.")

    def contains(self, point: tuple[float, float]) -> bool:
        """Return True if the point is inside or on the boundary of the polygon."""
        contour = np.array(self.vertices, dtype=np.int32).reshape((-1, 1, 2))
        return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


@dataclass(frozen=True)
class DirectedLine:
    """Directed virtual line segment defined by two pixel endpoints."""

    line_id: str
    start: tuple[int, int]
    end: tuple[int, int]
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if not self.line_id or not self.line_id.strip():
            raise ConfigError("line_id must be a non-empty string.")
        if self.start == self.end:
            raise ConfigError(f"Line '{self.line_id}' start and end must be distinct.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ConfigError(f"Line '{self.line_id}' tolerance must be >= 0.")

    @property
    def length(self) -> float:
        dx = float(self.end[0] - self.start[0])
        dy = float(self.end[1] - self.start[1])
        return math.hypot(dx, dy)

    def signed_distance(self, point: tuple[float, float]) -> float:
        """Return signed perpendicular distance from the directed line."""
        dx = float(self.end[0] - self.start[0])
        dy = float(self.end[1] - self.start[1])
        cross = dx * (point[1] - self.start[1]) - dy * (point[0] - self.start[0])
        return cross / self.length


@dataclass(frozen=True)
class AnalyticsConfig:
    """Container for configured restricted zones and directed lines."""

    zones: tuple[PolygonZone, ...] = ()
    lines: tuple[DirectedLine, ...] = ()
    source_path: Path | None = None


def load_analytics_config(config_path: str | Path) -> AnalyticsConfig:
    """Load and validate zones and lines from a JSON configuration file."""
    path = Path(config_path)
    if not path.exists() or not path.is_file():
        raise ConfigError(f"Configuration file does not exist: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to parse configuration file '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a JSON object.")

    zones_raw = raw.get("zones", [])
    lines_raw = raw.get("lines", [])
    if not isinstance(zones_raw, list) or not isinstance(lines_raw, list):
        raise ConfigError("'zones' and 'lines' must be JSON arrays.")

    seen_ids: set[str] = set()
    zones: list[PolygonZone] = []
    for item in zones_raw:
        if not isinstance(item, dict):
            raise ConfigError("Each zone entry must be a JSON object.")
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ConfigError("Zone 'id' must be a non-empty string.")
        if raw_id in seen_ids:
            raise ConfigError(f"Duplicate geometry ID: '{raw_id}'.")
        seen_ids.add(raw_id)

        verts_raw = item.get("vertices")
        if not isinstance(verts_raw, list):
            raise ConfigError(f"Zone '{raw_id}' must define a 'vertices' list.")
        vertices: list[tuple[int, int]] = []
        for pt in verts_raw:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ConfigError(f"Zone '{raw_id}' vertex must be [x, y].")
            vx = _parse_int_coord(pt[0], f"Zone '{raw_id}' x")
            vy = _parse_int_coord(pt[1], f"Zone '{raw_id}' y")
            vertices.append((vx, vy))
        zones.append(PolygonZone(zone_id=raw_id, vertices=tuple(vertices)))

    lines: list[DirectedLine] = []
    for item in lines_raw:
        if not isinstance(item, dict):
            raise ConfigError("Each line entry must be a JSON object.")
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ConfigError("Line 'id' must be a non-empty string.")
        if raw_id in seen_ids:
            raise ConfigError(f"Duplicate geometry ID: '{raw_id}'.")
        seen_ids.add(raw_id)

        start_raw = item.get("start")
        end_raw = item.get("end")
        if (
            not isinstance(start_raw, (list, tuple))
            or len(start_raw) != 2
            or not isinstance(end_raw, (list, tuple))
            or len(end_raw) != 2
        ):
            raise ConfigError(f"Line '{raw_id}' must define 'start' and 'end' as [x, y].")

        sx = _parse_int_coord(start_raw[0], f"Line '{raw_id}' start x")
        sy = _parse_int_coord(start_raw[1], f"Line '{raw_id}' start y")
        ex = _parse_int_coord(end_raw[0], f"Line '{raw_id}' end x")
        ey = _parse_int_coord(end_raw[1], f"Line '{raw_id}' end y")

        tol_raw = item.get("tolerance", 0.0)
        if isinstance(tol_raw, bool) or not isinstance(tol_raw, (int, float)):
            raise ConfigError(f"Line '{raw_id}' tolerance must be a number.")
        try:
            tolerance = float(tol_raw)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ConfigError(f"Line '{raw_id}' tolerance is invalid: {exc}") from exc
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ConfigError(f"Line '{raw_id}' tolerance must be finite and >= 0.")

        lines.append(
            DirectedLine(
                line_id=raw_id,
                start=(sx, sy),
                end=(ex, ey),
                tolerance=tolerance,
            )
        )

    return AnalyticsConfig(zones=tuple(zones), lines=tuple(lines), source_path=path.resolve())


@dataclass(frozen=True)
class Event:
    """Structured observation event generated by geometric rules."""

    event_type: str
    track_id: int
    frame_number: int
    timestamp_seconds: float
    geometry_id: str
    direction: str | None = None
    confidence: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _LineCrossingState:
    """Per-track, per-line crossing state machine."""

    last_stable_side: int = 0
    pending_dir: int = 0
    on_line_interior: bool = False
    contact_side: int = 0


class EventEvaluator:
    """Stateful per-job evaluator for zone-entry and line-crossing events."""

    def __init__(
        self,
        config: AnalyticsConfig,
        max_observation_gap_frames: int = DEFAULT_MAX_OBSERVATION_GAP_FRAMES,
    ) -> None:
        if max_observation_gap_frames < 1:
            raise ValueError("max_observation_gap_frames must be >= 1.")
        self.config = config
        self.max_observation_gap_frames = max_observation_gap_frames
        self._zone_inside: dict[tuple[int, str], bool] = {}
        self._prev_positions: dict[int, tuple[float, float]] = {}
        self._line_states: dict[tuple[int, str], _LineCrossingState] = {}
        self._last_seen_frame: dict[int, int] = {}

    def _reset_line_history(self, track_id: int) -> None:
        self._prev_positions.pop(track_id, None)
        for line in self.config.lines:
            self._line_states.pop((track_id, line.line_id), None)

    def evaluate_frame(
        self,
        tracked: Sequence[TrackedPerson],
        frame_number: int,
        timestamp_seconds: float,
    ) -> list[Event]:
        """Evaluate all tracked persons in the current frame and return new events."""
        events: list[Event] = []

        for person in tracked:
            prev_frame = self._last_seen_frame.get(person.track_id)
            if prev_frame is not None and (frame_number - prev_frame) > self.max_observation_gap_frames:
                self._reset_line_history(person.track_id)
            self._last_seen_frame[person.track_id] = frame_number

            ref = person.bottom_center
            bbox = (person.x1, person.y1, person.x2, person.y2)

            for zone in self.config.zones:
                key = (person.track_id, zone.zone_id)
                is_inside = zone.contains(ref)
                was_inside = self._zone_inside.get(key, False)
                if not was_inside and is_inside:
                    events.append(
                        Event(
                            event_type="ZONE_ENTRY",
                            track_id=person.track_id,
                            frame_number=frame_number,
                            timestamp_seconds=round(timestamp_seconds, 4),
                            geometry_id=zone.zone_id,
                            direction=None,
                            confidence=round(person.confidence, 4),
                            bbox=bbox,
                        )
                    )
                self._zone_inside[key] = is_inside

            prev_pos = self._prev_positions.get(person.track_id)
            for line in self.config.lines:
                line_key = (person.track_id, line.line_id)
                state = self._line_states.setdefault(line_key, _LineCrossingState())
                curr_dist = line.signed_distance(ref)
                curr_side = (
                    1 if curr_dist > line.tolerance else (-1 if curr_dist < -line.tolerance else 0)
                )

                if prev_pos is not None:
                    trav = _segment_proper_interior_traversal(prev_pos, ref, line.start, line.end)
                    if trav != 0:
                        state.pending_dir = trav
                        state.on_line_interior = False
                        state.contact_side = 0
                    elif _point_on_segment_interior(ref, line.start, line.end):
                        s_prev = _raw_signed_cross(prev_pos, line.start, line.end)
                        if not state.on_line_interior and s_prev != 0.0:
                            state.on_line_interior = True
                            state.contact_side = 1 if s_prev > 0.0 else -1
                    elif state.on_line_interior:
                        s_curr = _raw_signed_cross(ref, line.start, line.end)
                        if s_curr != 0.0:
                            curr_raw_side = 1 if s_curr > 0.0 else -1
                            if curr_raw_side != state.contact_side:
                                state.pending_dir = (
                                    1 if (state.contact_side < 0 and curr_raw_side > 0) else -1
                                )
                        state.on_line_interior = False
                        state.contact_side = 0

                if curr_side != 0:
                    prev_side = state.last_stable_side
                    expected_dir = (
                        1
                        if (prev_side < 0 and curr_side > 0)
                        else (-1 if (prev_side > 0 and curr_side < 0) else 0)
                    )
                    if expected_dir != 0 and state.pending_dir == expected_dir:
                        direction = (
                            "negative_to_positive" if expected_dir > 0 else "positive_to_negative"
                        )
                        events.append(
                            Event(
                                event_type="LINE_CROSSING",
                                track_id=person.track_id,
                                frame_number=frame_number,
                                timestamp_seconds=round(timestamp_seconds, 4),
                                geometry_id=line.line_id,
                                direction=direction,
                                confidence=round(person.confidence, 4),
                                bbox=bbox,
                            )
                        )

                    state.last_stable_side = curr_side
                    state.pending_dir = 0
                    state.on_line_interior = False
                    state.contact_side = 0

            self._prev_positions[person.track_id] = ref

        return events


def validate_events_export_path(
    events_out: str | Path,
    protected_paths: Sequence[str | Path],
) -> Path:
    """Validate that events_out does not collide with protected input/output/config files."""
    out_path = Path(events_out)
    try:
        out_resolved = out_path.resolve()
        for prot in protected_paths:
            prot_path = Path(prot)
            prot_resolved = prot_path.resolve()
            if out_resolved == prot_resolved:
                raise EventExportError(
                    f"Events output path cannot be the same as protected file: {out_path}"
                )
            if out_resolved.exists() and prot_resolved.exists():
                if os.path.samefile(out_resolved, prot_resolved):
                    raise EventExportError(
                        f"Events output path refers to the same file as protected file: {out_path}"
                    )
    except OSError as exc:
        raise EventExportError(
            f"Filesystem error while validating events export path '{out_path}': {exc}"
        ) from exc
    return out_path


def export_events_json(events: Sequence[Event], output_path: str | Path) -> Path:
    """Atomically write generated events to a JSON file."""
    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise EventExportError(
            f"Failed to create directory for events JSON '{path.parent}': {exc}"
        ) from exc

    payload = json.dumps([ev.to_dict() for ev in events], indent=2)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".border_x_events_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(payload)
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise EventExportError(f"Failed to write events JSON to '{path}': {exc}") from exc

    return path
