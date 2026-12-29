CREATE TABLE jobs (
    id TEXT PRIMARY KEY CHECK(length(trim(id)) > 0),
    status TEXT NOT NULL CHECK(status IN ('QUEUED','RUNNING','COMPLETED','FAILED')),
    mode TEXT NOT NULL CHECK(mode IN ('PROCESS','DETECT','TRACK','ANALYZE')),
    input_path TEXT NOT NULL CHECK(length(trim(input_path)) > 0),
    output_path TEXT UNIQUE CHECK(output_path IS NULL OR length(trim(output_path)) > 0),
    analytics_config_path TEXT,
    rules_config_path TEXT,
    settings_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(settings_json) AND json_type(settings_json)='object'),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    started_at TEXT,
    finished_at TEXT,
    frames_processed INTEGER CHECK(frames_processed >= 0),
    total_detections INTEGER CHECK(total_detections >= 0),
    unique_track_ids INTEGER CHECK(unique_track_ids >= 0),
    video_width INTEGER CHECK(video_width > 0),
    video_height INTEGER CHECK(video_height > 0),
    video_fps REAL CHECK(video_fps > 0 AND video_fps < 1e999),
    source_frame_count INTEGER CHECK(source_frame_count >= 0),
    duration_seconds REAL CHECK(duration_seconds >= 0 AND duration_seconds < 1e999),
    average_fps REAL CHECK(average_fps >= 0 AND average_fps < 1e999),
    error_code TEXT,
    error_message TEXT,
    CHECK(created_at IS NULL OR created_at IS strftime('%Y-%m-%dT%H:%M:%fZ', created_at, '+0 seconds')),
    CHECK(started_at IS NULL OR started_at IS strftime('%Y-%m-%dT%H:%M:%fZ', started_at, '+0 seconds')),
    CHECK(finished_at IS NULL OR finished_at IS strftime('%Y-%m-%dT%H:%M:%fZ', finished_at, '+0 seconds')),
    CHECK(started_at >= created_at),
    CHECK(finished_at >= coalesce(started_at, created_at)),
    CHECK(status != 'FAILED' OR (error_code IS NOT NULL AND finished_at IS NOT NULL)),
    CHECK(status != 'COMPLETED' OR (output_path IS NOT NULL AND frames_processed > 0
          AND started_at IS NOT NULL AND finished_at IS NOT NULL AND error_code IS NULL))
) STRICT;

CREATE TABLE events (
    job_id TEXT NOT NULL REFERENCES jobs(id),
    sequence_no INTEGER NOT NULL CHECK(sequence_no >= 1),
    frame_number INTEGER NOT NULL CHECK(frame_number >= 1),
    timestamp_seconds REAL NOT NULL CHECK(timestamp_seconds >= 0 AND timestamp_seconds < 1e999),
    confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
    bbox_json TEXT NOT NULL CHECK(json_valid(bbox_json) AND json_array_length(bbox_json)=4),
    track_id INTEGER NOT NULL CHECK(track_id >= 0),
    geometry_id TEXT NOT NULL CHECK(length(trim(geometry_id)) > 0),
    event_type TEXT NOT NULL,
    direction TEXT,
    CHECK((event_type='ZONE_ENTRY' AND direction IS NULL) OR
          (event_type='LINE_CROSSING' AND direction IS NOT NULL AND
           direction IN ('positive_to_negative','negative_to_positive'))),
    PRIMARY KEY(job_id, sequence_no)
) STRICT;

CREATE TABLE incidents (
    job_id TEXT NOT NULL REFERENCES jobs(id),
    incident_id TEXT NOT NULL CHECK(length(trim(incident_id)) > 0),
    source_video TEXT NOT NULL,
    first_frame INTEGER NOT NULL CHECK(first_frame >= 1),
    latest_frame INTEGER NOT NULL CHECK(latest_frame >= first_frame),
    first_timestamp_seconds REAL NOT NULL CHECK(first_timestamp_seconds >= 0),
    latest_timestamp_seconds REAL NOT NULL CHECK(latest_timestamp_seconds >= first_timestamp_seconds
                                                AND latest_timestamp_seconds < 1e999),
    priority_score INTEGER NOT NULL CHECK(priority_score BETWEEN 0 AND 100),
    severity TEXT NOT NULL CHECK(severity IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    explanation TEXT NOT NULL,
    triggered_rule_ids_json TEXT NOT NULL CHECK(json_valid(triggered_rule_ids_json) AND json_type(triggered_rule_ids_json)='array'),
    evidence_refs_json TEXT NOT NULL CHECK(json_valid(evidence_refs_json) AND json_type(evidence_refs_json)='array'),
    observation_count INTEGER NOT NULL CHECK(observation_count >= 1),
    status TEXT NOT NULL DEFAULT 'OPEN',
    track_id INTEGER NOT NULL CHECK(track_id >= 0),
    geometry_id TEXT NOT NULL CHECK(length(trim(geometry_id)) > 0),
    event_type TEXT NOT NULL,
    direction TEXT,
    CHECK((event_type='ZONE_ENTRY' AND direction IS NULL) OR
          (event_type='LINE_CROSSING' AND direction IS NOT NULL AND
           direction IN ('positive_to_negative','negative_to_positive'))),
    PRIMARY KEY(job_id, incident_id)
) STRICT;

CREATE INDEX jobs_queue ON jobs(status, created_at);
CREATE INDEX events_track ON events(job_id, track_id, frame_number);
CREATE INDEX incidents_severity ON incidents(job_id, severity);
CREATE INDEX incidents_priority ON incidents(job_id, priority_score DESC);

CREATE TRIGGER events_chronology_insert
BEFORE INSERT ON events
WHEN EXISTS (
    SELECT 1 FROM events prior
    WHERE prior.job_id = NEW.job_id AND prior.sequence_no < NEW.sequence_no
      AND (prior.frame_number > NEW.frame_number
           OR prior.timestamp_seconds > NEW.timestamp_seconds)
)
OR EXISTS (
    SELECT 1 FROM events later
    WHERE later.job_id = NEW.job_id AND later.sequence_no > NEW.sequence_no
      AND (later.frame_number < NEW.frame_number
           OR later.timestamp_seconds < NEW.timestamp_seconds)
)
BEGIN
    SELECT RAISE(ABORT, 'event chronology must be nondecreasing');
END;

CREATE TRIGGER events_chronology_update
BEFORE UPDATE OF sequence_no, frame_number, timestamp_seconds, job_id ON events
WHEN EXISTS (
    SELECT 1 FROM events prior
    WHERE prior.job_id = NEW.job_id AND prior.sequence_no < NEW.sequence_no
      AND (prior.frame_number > NEW.frame_number
           OR prior.timestamp_seconds > NEW.timestamp_seconds)
)
OR EXISTS (
    SELECT 1 FROM events later
    WHERE later.job_id = NEW.job_id AND later.sequence_no > NEW.sequence_no
      AND (later.frame_number < NEW.frame_number
           OR later.timestamp_seconds < NEW.timestamp_seconds)
)
BEGIN
    SELECT RAISE(ABORT, 'event chronology must be nondecreasing');
END;

CREATE TRIGGER incidents_consistency_insert
BEFORE INSERT ON incidents
WHEN EXISTS (SELECT 1 FROM jobs WHERE id = NEW.job_id AND input_path <> NEW.source_video)
 OR (NEW.severity <> CASE WHEN NEW.priority_score <= 24 THEN 'LOW'
                          WHEN NEW.priority_score <= 49 THEN 'MEDIUM'
                          WHEN NEW.priority_score <= 74 THEN 'HIGH'
                          ELSE 'CRITICAL' END)
BEGIN
    SELECT RAISE(ABORT, 'incident is inconsistent with job or score');
END;

CREATE TRIGGER incidents_consistency_update
BEFORE UPDATE OF job_id, source_video, priority_score, severity ON incidents
WHEN EXISTS (SELECT 1 FROM jobs WHERE id = NEW.job_id AND input_path <> NEW.source_video)
 OR (NEW.severity <> CASE WHEN NEW.priority_score <= 24 THEN 'LOW'
                          WHEN NEW.priority_score <= 49 THEN 'MEDIUM'
                          WHEN NEW.priority_score <= 74 THEN 'HIGH'
                          ELSE 'CRITICAL' END)
BEGIN
    SELECT RAISE(ABORT, 'incident is inconsistent with job or score');
END;
