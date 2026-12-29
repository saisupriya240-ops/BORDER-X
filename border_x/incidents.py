"""Explainable risk scoring and incident records for BORDER-X Phase 4."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import uuid

from border_x.events import Event

SUPPORTED_EVENT_TYPES = frozenset({"ZONE_ENTRY", "LINE_CROSSING"})
DEFAULT_BASE_SCORES: dict[str, int] = {
    "ZONE_ENTRY": 60,
    "LINE_CROSSING": 45,
}
DEFAULT_RULE_IDS: dict[str, str] = {
    "ZONE_ENTRY": "RULE_ZONE_ENTRY_BASE",
    "LINE_CROSSING": "RULE_LINE_CROSSING_BASE",
}
DEFAULT_DEDUP_WINDOW_SECONDS = 10.0
DEFAULT_MAX_EVIDENCE_REFS = 20

_ALLOWED_CONFIG_KEYS = frozenset(
    {"base_scores", "geometry_adjustments", "dedup_window_seconds", "max_evidence_refs"}
)


class IncidentConfigError(ValueError):
    """Raised when incident rule configuration is invalid."""


class IncidentEvaluationError(ValueError):
    """Raised when event inputs or chronology are invalid during incident evaluation."""


class IncidentExportError(RuntimeError):
    """Raised when incident JSON validation or export fails."""


def clamp_score(score: int) -> int:
    """Clamp an integer priority score to [0, 100]."""
    return max(0, min(100, score))


def severity_for_score(score: int) -> str:
    """Map a priority score in [0, 100] to an operational priority band."""
    clamped = clamp_score(score)
    if clamped <= 24:
        return "LOW"
    if clamped <= 49:
        return "MEDIUM"
    if clamped <= 74:
        return "HIGH"
    return "CRITICAL"


def _parse_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IncidentConfigError(f"{context} must be an integer, got {type(value).__name__}.")
    return value


@dataclass(frozen=True)
class IncidentRulesConfig:
    """Deterministic configuration for Phase 4 incident scoring and deduplication."""

    base_scores: dict[str, int]
    geometry_adjustments: dict[str, int]
    dedup_window_seconds: float = DEFAULT_DEDUP_WINDOW_SECONDS
    max_evidence_refs: int = DEFAULT_MAX_EVIDENCE_REFS
    source_path: Path | None = None

    def __post_init__(self) -> None:
        for ev_type, score in self.base_scores.items():
            if ev_type not in SUPPORTED_EVENT_TYPES:
                raise IncidentConfigError(f"Unsupported event type in base_scores: '{ev_type}'.")
            if isinstance(score, bool) or not isinstance(score, int):
                raise IncidentConfigError(f"Base score for '{ev_type}' must be an integer.")
        for geom_id, adj in self.geometry_adjustments.items():
            if not isinstance(geom_id, str) or not geom_id.strip():
                raise IncidentConfigError("geometry_adjustments keys must be non-empty strings.")
            if isinstance(adj, bool) or not isinstance(adj, int):
                raise IncidentConfigError(f"Adjustment for '{geom_id}' must be an integer.")
        if isinstance(self.dedup_window_seconds, bool) or not isinstance(
            self.dedup_window_seconds, (int, float)
        ):
            raise IncidentConfigError("dedup_window_seconds must be a number.")
        try:
            dw = float(self.dedup_window_seconds)
        except (OverflowError, ValueError, TypeError) as exc:
            raise IncidentConfigError(f"dedup_window_seconds is invalid: {exc}") from exc
        if not math.isfinite(dw) or dw < 0.0:
            raise IncidentConfigError(
                f"dedup_window_seconds must be finite and >= 0, got {self.dedup_window_seconds}."
            )
        if isinstance(self.max_evidence_refs, bool) or not isinstance(self.max_evidence_refs, int) or self.max_evidence_refs < 1:
            raise IncidentConfigError("max_evidence_refs must be an integer >= 1.")

    @classmethod
    def default(cls) -> IncidentRulesConfig:
        return cls(
            base_scores=dict(DEFAULT_BASE_SCORES),
            geometry_adjustments={},
            dedup_window_seconds=DEFAULT_DEDUP_WINDOW_SECONDS,
            max_evidence_refs=DEFAULT_MAX_EVIDENCE_REFS,
        )


def load_incident_rules(config_path: str | Path) -> IncidentRulesConfig:
    """Load and strictly validate Phase 4 incident rules from a JSON file."""
    path = Path(config_path)
    if not path.exists() or not path.is_file():
        raise IncidentConfigError(f"Incident rules file does not exist: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IncidentConfigError(f"Failed to parse incident rules '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise IncidentConfigError("Incident rules root must be a JSON object.")

    unknown_keys = set(raw.keys()) - _ALLOWED_CONFIG_KEYS
    if unknown_keys:
        raise IncidentConfigError(f"Unknown incident rule configuration keys: {sorted(unknown_keys)}")

    base_scores = dict(DEFAULT_BASE_SCORES)
    if "base_scores" in raw:
        bs_raw = raw["base_scores"]
        if not isinstance(bs_raw, dict):
            raise IncidentConfigError("'base_scores' must be a JSON object.")
        for k, v in bs_raw.items():
            if k not in SUPPORTED_EVENT_TYPES:
                raise IncidentConfigError(f"Unsupported event type in base_scores: '{k}'.")
            base_scores[k] = _parse_int(v, f"base_scores['{k}']")

    geometry_adjustments: dict[str, int] = {}
    if "geometry_adjustments" in raw:
        ga_raw = raw["geometry_adjustments"]
        if not isinstance(ga_raw, dict):
            raise IncidentConfigError("'geometry_adjustments' must be a JSON object.")
        for k, v in ga_raw.items():
            geometry_adjustments[str(k)] = _parse_int(v, f"geometry_adjustments['{k}']")

    dedup_window = DEFAULT_DEDUP_WINDOW_SECONDS
    if "dedup_window_seconds" in raw:
        dw_raw = raw["dedup_window_seconds"]
        if isinstance(dw_raw, bool) or not isinstance(dw_raw, (int, float)):
            raise IncidentConfigError("'dedup_window_seconds' must be a number.")
        try:
            dedup_window = float(dw_raw)
        except (OverflowError, ValueError, TypeError) as exc:
            raise IncidentConfigError(f"'dedup_window_seconds' is invalid: {exc}") from exc

    max_refs = DEFAULT_MAX_EVIDENCE_REFS
    if "max_evidence_refs" in raw:
        max_refs = _parse_int(raw["max_evidence_refs"], "max_evidence_refs")

    return IncidentRulesConfig(
        base_scores=base_scores,
        geometry_adjustments=geometry_adjustments,
        dedup_window_seconds=dedup_window,
        max_evidence_refs=max_refs,
        source_path=path.resolve(),
    )


@dataclass(frozen=True)
class EvidenceRef:
    """Reference to a supporting frame observation in the source video."""

    frame_number: int
    timestamp_seconds: float


@dataclass
class Incident:
    """Structured, explainable operational priority incident record.

    Note: track_id is a temporary tracker-local identifier, not a real-world identity.
    """

    incident_id: str
    job_id: str
    event_type: str
    track_id: int
    geometry_id: str
    direction: str | None
    source_video: str
    first_frame: int
    latest_frame: int
    first_timestamp_seconds: float
    latest_timestamp_seconds: float
    priority_score: int
    severity: str
    explanation: str
    triggered_rule_ids: tuple[str, ...]
    evidence_refs: tuple[EvidenceRef, ...]
    observation_count: int = 1
    status: str = "OPEN"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IncidentRuleEngine:
    """Deterministic rule engine that converts Phase 3 events into deduplicated incidents."""

    def __init__(self, config: IncidentRulesConfig | None = None) -> None:
        self.config = config or IncidentRulesConfig.default()

    def evaluate_events(
        self,
        events: Sequence[Event],
        source_video: str,
        job_id: str | None = None,
    ) -> list[Incident]:
        """Score and deduplicate a sequence of Phase 3 events for one video job."""
        resolved_job_id = job_id if job_id is not None else uuid.uuid4().hex[:12]
        incidents: list[Incident] = []
        active_by_key: dict[tuple[str, str, int, str, str, str | None], Incident] = {}
        prev_frame: int | None = None
        prev_ts: float | None = None
        window_dec = Decimal(str(self.config.dedup_window_seconds))

        for event in events:
            if event.event_type not in self.config.base_scores:
                raise IncidentEvaluationError(f"Unknown event type: '{event.event_type}'.")
            if isinstance(event.track_id, bool) or not isinstance(event.track_id, int) or event.track_id < 0:
                raise IncidentEvaluationError(f"Invalid track_id: {event.track_id!r}.")
            if isinstance(event.frame_number, bool) or not isinstance(event.frame_number, int) or event.frame_number < 1:
                raise IncidentEvaluationError(f"Invalid frame_number: {event.frame_number!r}.")
            if (
                isinstance(event.timestamp_seconds, bool)
                or not isinstance(event.timestamp_seconds, (int, float))
            ):
                raise IncidentEvaluationError(f"Invalid timestamp_seconds: {event.timestamp_seconds!r}.")
            try:
                ts_float = float(event.timestamp_seconds)
            except (OverflowError, ValueError, TypeError) as exc:
                raise IncidentEvaluationError(f"Invalid timestamp_seconds: {exc}") from exc
            if not math.isfinite(ts_float) or ts_float < 0.0:
                raise IncidentEvaluationError(f"Invalid timestamp_seconds: {event.timestamp_seconds!r}.")
            if not isinstance(event.geometry_id, str) or not event.geometry_id.strip():
                raise IncidentEvaluationError("Event geometry_id must be a non-empty string.")
            if event.event_type == "LINE_CROSSING" and (
                not isinstance(event.direction, str)
                or event.direction not in {"positive_to_negative", "negative_to_positive"}
            ):
                raise IncidentEvaluationError(
                    f"LINE_CROSSING direction must be 'positive_to_negative' or 'negative_to_positive', got {event.direction!r}."
                )
            if event.event_type == "ZONE_ENTRY" and event.direction is not None:
                raise IncidentEvaluationError(
                    f"ZONE_ENTRY direction must be None, got {event.direction!r}."
                )

            if prev_frame is not None and event.frame_number < prev_frame:
                raise IncidentEvaluationError(
                    f"Out-of-order event frame_number: {event.frame_number} < {prev_frame}."
                )
            if prev_ts is not None and event.timestamp_seconds < prev_ts:
                raise IncidentEvaluationError(
                    f"Out-of-order event timestamp_seconds: {event.timestamp_seconds} < {prev_ts}."
                )
            prev_frame = event.frame_number
            prev_ts = float(event.timestamp_seconds)

            base_score = self.config.base_scores[event.event_type]
            adj = self.config.geometry_adjustments.get(event.geometry_id, 0)
            raw_score = base_score + adj
            score = clamp_score(raw_score)
            severity = severity_for_score(score)

            rule_ids = [DEFAULT_RULE_IDS[event.event_type]]
            if event.geometry_id in self.config.geometry_adjustments:
                rule_ids.append(f"RULE_GEOM_ADJ_{event.geometry_id}")

            explanation = (
                f"{event.event_type} on '{event.geometry_id}' by temporary track_id={event.track_id} "
                f"(base={base_score}, geom_adj={adj}, final={score}, severity={severity}; "
                f"rules={', '.join(rule_ids)})."
            )

            dedup_key = (
                source_video,
                resolved_job_id,
                event.track_id,
                event.event_type,
                event.geometry_id,
                event.direction,
            )
            existing = active_by_key.get(dedup_key)
            new_ref = EvidenceRef(
                frame_number=event.frame_number,
                timestamp_seconds=event.timestamp_seconds,
            )

            if existing is not None:
                elapsed_dec = Decimal(str(event.timestamp_seconds)) - Decimal(
                    str(existing.latest_timestamp_seconds)
                )
                if elapsed_dec <= window_dec:
                    existing.latest_frame = event.frame_number
                    existing.latest_timestamp_seconds = event.timestamp_seconds
                    existing.observation_count += 1
                    if len(existing.evidence_refs) < self.config.max_evidence_refs:
                        existing.evidence_refs = (*existing.evidence_refs, new_ref)
                    continue

            inc_id = f"INC-{resolved_job_id[:8]}-{len(incidents) + 1:04d}"
            incident = Incident(
                incident_id=inc_id,
                job_id=resolved_job_id,
                event_type=event.event_type,
                track_id=event.track_id,
                geometry_id=event.geometry_id,
                direction=event.direction,
                source_video=source_video,
                first_frame=event.frame_number,
                latest_frame=event.frame_number,
                first_timestamp_seconds=event.timestamp_seconds,
                latest_timestamp_seconds=event.timestamp_seconds,
                priority_score=score,
                severity=severity,
                explanation=explanation,
                triggered_rule_ids=tuple(rule_ids),
                evidence_refs=(new_ref,),
                observation_count=1,
                status="OPEN",
            )
            incidents.append(incident)
            active_by_key[dedup_key] = incident

        return incidents


def validate_incidents_export_path(
    incidents_out: str | Path,
    protected_paths: Sequence[str | Path],
) -> Path:
    """Validate that incidents_out does not collide with protected files."""
    out_path = Path(incidents_out)
    try:
        out_resolved = out_path.resolve()
        for prot in protected_paths:
            prot_path = Path(prot)
            prot_resolved = prot_path.resolve()
            if out_resolved == prot_resolved:
                raise IncidentExportError(
                    f"Incidents output path cannot be the same as protected file: {out_path}"
                )
            if out_resolved.exists() and prot_resolved.exists():
                if os.path.samefile(out_resolved, prot_resolved):
                    raise IncidentExportError(
                        f"Incidents output path refers to the same file as protected file: {out_path}"
                    )
    except OSError as exc:
        raise IncidentExportError(
            f"Filesystem error while validating incidents export path '{out_path}': {exc}"
        ) from exc
    return out_path


class _Omitted:
    """Distinct from an explicitly absent job resource (None)."""


_OMITTED = _Omitted()


@dataclass
class _Publication:
    # Private to one context. Constructing or copying via dataclasses.replace
    # cannot authorize replacement of a pre-existing report.
    identity: tuple[int, int, int, int] | None = None


def _identity(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class IncidentExportContext:
    """Job paths and optional authority to refresh a report created by this context."""

    source_video: str | Path
    processed_video: str | Path | None = None
    analytics_config: str | Path | None | _Omitted = _OMITTED
    rules_config: str | Path | None | _Omitted = _OMITTED
    events_json: str | Path | None | _Omitted = _OMITTED
    extra_protected: tuple[str | Path, ...] = ()
    allow_overwrite: bool = False
    authorized_target: str | Path | None = None
    _publication: _Publication = field(default_factory=_Publication, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.allow_overwrite, bool):
            raise IncidentExportError("allow_overwrite must be a boolean.")
        if self.allow_overwrite:
            if self.processed_video is None:
                raise IncidentExportError("Replacement requires processed_video.")
            if self.authorized_target is None:
                raise IncidentExportError("Replacement requires authorized_target.")
            for name in ("analytics_config", "rules_config", "events_json"):
                if getattr(self, name) is _OMITTED:
                    raise IncidentExportError(f"Declare {name} explicitly (None if absent).")

        # Pin relative names to this job even if the working directory changes.
        for name in ("source_video", "processed_video", "analytics_config",
                     "rules_config", "events_json", "authorized_target"):
            value = getattr(self, name)
            if name != "source_video" and (value is None or value is _OMITTED):
                continue
            object.__setattr__(self, name, self._job_path(value, name))
        object.__setattr__(self, "extra_protected", tuple(
            self._job_path(item, "extra_protected") for item in self.extra_protected
        ))

    @staticmethod
    def _job_path(value: object, name: str) -> Path:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise IncidentExportError(f"{name} must be a non-empty path.")
        return Path(value).absolute()

    def protected_paths(self) -> list[str | Path]:
        paths: list[str | Path] = [self.source_video, *self.extra_protected]
        for item in (self.processed_video, self.analytics_config, self.rules_config, self.events_json):
            if isinstance(item, (str, Path)):
                paths.append(item)
        return paths


def _publish_new(staged: Path, destination: Path) -> None:
    """Publish a closed sibling without ever replacing a competing entry."""
    if os.name == "nt":
        # Windows rename fails if the destination exists. POSIX rename replaces it.
        os.rename(staged, destination)
    else:
        os.link(staged, destination)


def export_incidents_json(
    incidents: Sequence[Incident],
    output_path: str | Path,
    context: IncidentExportContext,
) -> Path:
    """Create a report exclusively, or refresh this context's own prior publication."""
    if not isinstance(context, IncidentExportContext):
        raise IncidentExportError("context must be an IncidentExportContext instance.")

    protected = context.protected_paths()
    protected.extend(inc.source_video for inc in incidents if inc.source_video)
    path = Path(output_path).absolute()
    validate_incidents_export_path(path, protected)
    if context.allow_overwrite and path != context.authorized_target:
        raise IncidentExportError("Output path does not match authorized_target.")

    try:
        payload = json.dumps([inc.to_dict() for inc in incidents], indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise IncidentExportError(f"Failed to serialize incidents to strict JSON: {exc}") from exc

    previous = context._publication.identity if context.allow_overwrite else None
    staged: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".border_x_incidents_", suffix=".tmp", delete=False,
        ) as tmp_file:
            staged = Path(tmp_file.name)
            tmp_file.write(payload)

        # Close before publication for Windows. Check aliases again after staging.
        validate_incidents_export_path(path, protected)
        identity = _identity(staged) if context.allow_overwrite else None
        if previous is None:
            _publish_new(staged, path)
            if os.name == "nt":
                staged = None  # rename consumed the staging name
        else:
            if path.is_symlink() or not previous[1] or _identity(path) != previous:
                raise IncidentExportError("Authorized incident report changed since publication.")
            os.replace(staged, path)
            staged = None
        if context.allow_overwrite:
            context._publication.identity = identity
    except FileExistsError as exc:
        raise IncidentExportError(f"Incidents output file already exists: {path}") from exc
    except OSError as exc:
        raise IncidentExportError(f"Failed to write incidents JSON to '{path}': {exc}") from exc
    finally:
        # Never unlink the destination, even when another publisher won the race.
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError as exc:
                raise IncidentExportError(f"Failed to clean up staged report '{staged}': {exc}") from exc
    return Path(output_path)
