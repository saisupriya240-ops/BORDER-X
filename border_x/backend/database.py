"""Short-lived SQLite connections for local BORDER-X data."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re

from .settings import Settings

BUSY_TIMEOUT_MS = 5000
SCHEMA_VERSION = 1
APPLICATION_ID = 0x42524458  # BRDX
_AUX_SUFFIXES = ("-journal", "-wal", "-shm")
_REQUIRED_TABLES = {
    "jobs": {"id", "status", "mode", "input_path", "output_path", "created_at", "started_at", "finished_at", "frames_processed"},
    "events": {"job_id", "sequence_no", "frame_number", "timestamp_seconds", "confidence", "bbox_json", "track_id", "geometry_id", "event_type", "direction"},
    "incidents": {"job_id", "incident_id", "source_video", "first_frame", "latest_frame", "first_timestamp_seconds", "latest_timestamp_seconds", "priority_score", "severity", "evidence_refs_json", "observation_count"},
}
_REQUIRED_INDEXES = {"jobs_queue", "events_track", "incidents_severity", "incidents_priority"}
_REQUIRED_TRIGGERS = {
    "events_chronology_insert", "events_chronology_update",
    "incidents_consistency_insert", "incidents_consistency_update",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@contextmanager
def connection(settings: Settings) -> Iterator[sqlite3.Connection]:
    """Open an autocommit connection. Use transaction() for grouped writes."""
    with closing(sqlite3.connect(settings.database, isolation_level=None,
                                 timeout=BUSY_TIMEOUT_MS / 1000)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA synchronous = FULL")
        yield db


@contextmanager
def transaction(db: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Acquire the write lock before making changes. Nested writes are unsupported."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise


def initialize(settings: Settings) -> None:
    _preflight_fresh_database(settings.database)
    settings.database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with connection(settings) as db:
        with transaction(db):
            version = db.execute("PRAGMA user_version").fetchone()[0]
            app_id = db.execute("PRAGMA application_id").fetchone()[0]
            if (app_id, version) == (0, 0) and not db.execute(
                "SELECT 1 FROM sqlite_schema LIMIT 1"
            ).fetchone():
                _create_schema(db)
            elif (app_id, version) != (APPLICATION_ID, SCHEMA_VERSION):
                raise sqlite3.DatabaseError("Unrecognized or unsupported database schema")
            else:
                _validate_schema(db)
        # Only change journal mode for our own database. SQLite may retain its
        # existing mode when WAL is unavailable.
        db.execute("PRAGMA journal_mode = WAL").fetchone()


def _create_schema(db: sqlite3.Connection) -> None:
    # executescript() can implicitly commit an open transaction.
    script = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    if statement.strip():
        raise sqlite3.DatabaseError("Incomplete schema statement")
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    db.execute(f"PRAGMA application_id = {APPLICATION_ID}")


def _preflight_fresh_database(path: Path) -> None:
    """Reject auxiliary-name collisions before SQLite can open a new database.

    This closes the common accidental-collision case. A concurrent external
    process can still create a file after this check, so the data directory
    should not be shared with untrusted writers.
    """
    if path.exists():
        return
    for suffix in _AUX_SUFFIXES:
        candidate = Path(str(path) + suffix)
        if candidate.exists() or candidate.is_symlink():
            raise sqlite3.DatabaseError(
                f"Cannot initialize database because auxiliary path already exists: {candidate}"
            )


def _validate_schema(db: sqlite3.Connection) -> None:
    tables = {
        row[0]: {column[1] for column in db.execute(f"PRAGMA table_info({row[0]})")}
        for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        if row[0] in _REQUIRED_TABLES
    }
    if tables.keys() != _REQUIRED_TABLES.keys() or any(
        not columns >= _REQUIRED_TABLES[name] for name, columns in tables.items()
    ):
        raise sqlite3.DatabaseError("Recognized database has an incomplete schema")
    indexes = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='index'")}
    if not _REQUIRED_INDEXES <= indexes:
        raise sqlite3.DatabaseError("Recognized database is missing required indexes")
    triggers = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='trigger'")}
    if not _REQUIRED_TRIGGERS <= triggers:
        raise sqlite3.DatabaseError("Recognized database is missing required integrity triggers")
    primary_keys = {
        "jobs": ["id"],
        "events": ["job_id", "sequence_no"],
        "incidents": ["job_id", "incident_id"],
    }
    for table, expected in primary_keys.items():
        actual = [row[1] for row in sorted(
            db.execute(f"PRAGMA table_info({table})"), key=lambda row: row[5]
        ) if row[5]]
        if actual != expected:
            raise sqlite3.DatabaseError(f"Recognized database has an invalid primary key on {table}")
    expected = _authoritative_definitions()
    actual = {
        (row[0], row[1]): _canonical_sql(row[2])
        for row in db.execute("SELECT type, name, sql FROM sqlite_schema WHERE sql IS NOT NULL")
        if (row[0], row[1]) in expected
    }
    for key, expected_sql in expected.items():
        if actual.get(key) != expected_sql:
            raise sqlite3.DatabaseError(
                f"Recognized database has an incompatible definition for {key[0]} {key[1]}"
            )
    foreign_keys = list(db.execute("PRAGMA foreign_key_list(events)")) + list(
        db.execute("PRAGMA foreign_key_list(incidents)")
    )
    if not all(row[2] == "jobs" for row in foreign_keys) or len(foreign_keys) < 2:
        raise sqlite3.DatabaseError("Recognized database is missing job foreign keys")


def _canonical_sql(sql: str) -> str:
    """Normalize SQL outside quoted regions, preserving quoted semantics.

    SQLite's schema text is compared without a SQL parser. Quoted strings and
    identifiers are copied byte-for-byte, including escaped quote characters.
    Outside quotes, case and runs of whitespace are normalized. Unterminated
    quoted regions are rejected conservatively by returning a sentinel value.
    """
    output: list[str] = []
    token: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(sql):
        char = sql[i]
        if quote is None:
            if char in ("'", '"', "`", "["):
                if token:
                    output.append(re.sub(r"\s+", " ", "".join(token)).lower())
                    token.clear()
                quote = "]" if char == "[" else char
                output.append(char)
            else:
                token.append(char)
        else:
            output.append(char)
            if char == quote:
                if i + 1 < len(sql) and sql[i + 1] == quote and quote != "]":
                    output.append(sql[i + 1])
                    i += 1
                else:
                    quote = None
            elif quote == "]" and char == "]":
                quote = None
        i += 1
    if quote is not None:
        return "<unterminated-quoted-schema>"
    if token:
        output.append(re.sub(r"\s+", " ", "".join(token)).lower())
    return "".join(output).strip()


def _authoritative_definitions() -> dict[tuple[str, str], str]:
    """Compile schema.sql in memory and use SQLite's stored definitions as V1 truth."""
    db = sqlite3.connect(":memory:")
    try:
        script = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        statement = ""
        for line in script.splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                db.execute(statement)
                statement = ""
        if statement.strip():
            raise sqlite3.DatabaseError("Incomplete authoritative schema")
        names = set(_REQUIRED_TABLES) | _REQUIRED_INDEXES | _REQUIRED_TRIGGERS
        return {
            (row[0], row[1]): _canonical_sql(row[2])
            for row in db.execute("SELECT type, name, sql FROM sqlite_schema WHERE sql IS NOT NULL")
            if row[1] in names
        }
    finally:
        db.close()
