import sqlite3
from pathlib import Path

import pytest

from border_x.backend import database
from border_x.backend.database import _canonical_sql, connection, initialize, transaction, utc_now
from border_x.backend.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(tmp_path / "db/test.sqlite3", tmp_path / "jobs", tmp_path / "recordings")


@pytest.fixture
def db(settings):
    initialize(settings)
    with connection(settings) as conn:
        yield conn


def job(db, key="a", status="QUEUED"):
    db.execute("INSERT INTO jobs(id,status,mode,input_path) VALUES (?,?,'ANALYZE','cam.mp4')",
               (key, status))


def event(db, key="a", seq=1):
    db.execute("""
        INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
                           frame_number,timestamp_seconds,confidence,bbox_json)
        VALUES (?,?,7,'gate','ZONE_ENTRY',4,0.12,0.9,'[1,2,3,4]')
    """, (key, seq))


def incident(db, key="a", score=60):
    db.execute("""
        INSERT INTO incidents(job_id,incident_id,source_video,track_id,geometry_id,event_type,
            first_frame,latest_frame,first_timestamp_seconds,latest_timestamp_seconds,
            priority_score,severity,explanation,triggered_rule_ids_json,evidence_refs_json,observation_count)
        VALUES (?,'i1','cam.mp4',7,'gate','ZONE_ENTRY',4,9,0.12,0.32,
                ?,'HIGH','entry','["rule"]','[]',2)
    """, (key, score))


def test_initialize_and_reopen(settings):
    assert not settings.database.exists()
    initialize(settings)
    with connection(settings) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")} == {
            "jobs", "events", "incidents"}
        with transaction(db):
            job(db)
            event(db)
            incident(db)
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")
    initialize(settings)
    with connection(settings) as reopened:
        assert reopened.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert reopened.execute("SELECT created_at FROM jobs").fetchone()[0].endswith("Z")
        assert reopened.execute("SELECT frame_number FROM events").fetchone()[0] == 4
        assert reopened.execute("SELECT observation_count FROM incidents").fetchone()[0] == 2


@pytest.mark.parametrize("insert", [event, incident])
def test_foreign_keys(db, insert):
    with pytest.raises(sqlite3.IntegrityError):
        insert(db)


def test_job_status_and_empty_results(db):
    with pytest.raises(sqlite3.IntegrityError):
        job(db, status="UNKNOWN")
    job(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE jobs SET started_at='2026-01-01'")
    now = utc_now()
    db.execute("""UPDATE jobs SET status='COMPLETED', started_at=?, finished_at=?,
                  frames_processed=10, output_path='out.mp4'""", (now, now))
    assert not db.execute("SELECT * FROM events").fetchall()
    assert not db.execute("SELECT * FROM incidents").fetchall()


@pytest.mark.parametrize("score", [-1, 101, 2.5])
def test_bad_score(db, score):
    job(db)
    with pytest.raises(sqlite3.IntegrityError):
        incident(db, score=score)


def test_identity_and_order(db):
    for key in ("a", "b"):
        job(db, key)
        incident(db, key)
        for seq in (1, 2, 3):
            event(db, key, seq)
    assert [r[0] for r in db.execute(
        "SELECT sequence_no FROM events WHERE job_id='a' ORDER BY sequence_no")] == [1, 2, 3]
    assert db.execute("SELECT count(*) FROM incidents WHERE incident_id='i1'").fetchone()[0] == 2
    for insert in (event, incident):
        with pytest.raises(sqlite3.IntegrityError):
            insert(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE incidents SET latest_frame=3")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE incidents SET latest_timestamp_seconds=0.01")


def test_rollback_and_retry(db):
    job(db)
    with pytest.raises(sqlite3.IntegrityError):
        with transaction(db):
            db.execute("UPDATE jobs SET status='RUNNING'")
            event(db)
            incident(db)
            incident(db)
    assert not db.in_transaction
    assert db.execute("SELECT status FROM jobs").fetchone()[0] == "QUEUED"
    with transaction(db):
        event(db)
        incident(db)


def test_migration_rollback(settings, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", lambda *a, **kw: "CREATE TABLE test(x);\nINVALID;")
        with pytest.raises(sqlite3.DatabaseError):
            initialize(settings)
    with connection(settings) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert not db.execute("SELECT * FROM sqlite_schema").fetchall()
    initialize(settings)


def test_lock_timeout_then_retry(db, settings, monkeypatch):
    monkeypatch.setattr(database, "BUSY_TIMEOUT_MS", 50)
    with connection(settings) as other:
        with transaction(db):
            job(db)
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                with transaction(other):
                    pytest.fail("second writer acquired lock")
        with transaction(other):
            job(other, "b")


def test_unrelated_database_unchanged(settings):
    settings.database.parent.mkdir()
    with connection(settings) as db:
        db.execute("CREATE TABLE unrelated(x)")
        db.execute("PRAGMA user_version = 1")
    original = settings.database.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="Unrecognized"):
        initialize(settings)
    assert settings.database.read_bytes() == original


def test_auxiliary_collision_rejected_without_touching_bytes(settings):
    for suffix in ("-journal", "-wal", "-shm"):
        candidate = Path(str(settings.database) + suffix)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_bytes(b"do not touch")
        with pytest.raises(sqlite3.DatabaseError, match="auxiliary"):
            initialize(settings)
        assert candidate.read_bytes() == b"do not touch"
        candidate.unlink()


def test_missing_required_table_rejected_without_rebuild(settings):
    initialize(settings)
    with connection(settings) as db:
        db.execute("DROP TABLE events")
    with pytest.raises(sqlite3.DatabaseError, match="incomplete schema"):
        initialize(settings)


def test_completed_job_requires_nonempty_output_and_positive_frames(db):
    job(db)
    now = utc_now()
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE jobs SET status='COMPLETED', started_at=?, finished_at=?, frames_processed=0, output_path=''", (now, now))


def test_event_chronology_trigger(db):
    job(db)
    event(db, seq=1)
    with pytest.raises(sqlite3.IntegrityError, match="chronology"):
        db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
            frame_number,timestamp_seconds,confidence,bbox_json)
            VALUES ('a',2,7,'gate','ZONE_ENTRY',3,0.11,0.9,'[1,2,3,4]')""")
    with transaction(db):
        db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
            frame_number,timestamp_seconds,confidence,bbox_json)
            VALUES ('a',2,7,'gate','ZONE_ENTRY',4,0.12,0.9,'[1,2,3,4]')""")


def test_event_reverse_insertion_and_between_neighbors_rejected(db):
    job(db)
    with transaction(db):
        db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
            frame_number,timestamp_seconds,confidence,bbox_json)
            VALUES ('a',2,7,'gate','ZONE_ENTRY',20,2.0,0.9,'[1,2,3,4]')""")
    with pytest.raises(sqlite3.IntegrityError, match="chronology"):
        db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
            frame_number,timestamp_seconds,confidence,bbox_json)
            VALUES ('a',1,7,'gate','ZONE_ENTRY',30,3.0,0.9,'[1,2,3,4]')""")
    with transaction(db):
        db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
            frame_number,timestamp_seconds,confidence,bbox_json)
            VALUES ('a',4,7,'gate','ZONE_ENTRY',40,4.0,0.9,'[1,2,3,4]')""")
    with pytest.raises(sqlite3.IntegrityError, match="chronology"):
        db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
            frame_number,timestamp_seconds,confidence,bbox_json)
            VALUES ('a',3,7,'gate','ZONE_ENTRY',50,3.0,0.9,'[1,2,3,4]')""")


def test_event_equal_frame_time_and_cross_job_isolation(db):
    job(db, "a")
    job(db, "b")
    with transaction(db):
        for key in ("a", "b"):
            for seq in (1, 2):
                db.execute("""INSERT INTO events(job_id,sequence_no,track_id,geometry_id,event_type,
                    frame_number,timestamp_seconds,confidence,bbox_json)
                    VALUES (?, ?, 7,'gate','ZONE_ENTRY',10,1.0,0.9,'[1,2,3,4]')""", (key, seq))
    assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 4


def test_schema_definition_changes_rejected_without_data_loss(settings):
    initialize(settings)
    with connection(settings) as db:
        db.execute("INSERT INTO jobs(id,status,mode,input_path) VALUES ('keep','QUEUED','ANALYZE','cam.mp4')")
        db.execute("PRAGMA writable_schema=ON")
        db.execute("UPDATE sqlite_schema SET sql=replace(sql, 'CHECK(status IN (''QUEUED'',''RUNNING'',''COMPLETED'',''FAILED''))', 'CHECK(length(status)>0)') WHERE name='jobs' AND type='table'")
        db.execute("UPDATE sqlite_schema SET sql='CREATE TRIGGER events_chronology_insert BEFORE INSERT ON events BEGIN SELECT 1; END' WHERE name='events_chronology_insert'")
        db.execute("UPDATE sqlite_schema SET sql=replace(sql, 'CREATE INDEX events_track ON events(job_id, track_id, frame_number)', 'CREATE INDEX events_track ON events(job_id)') WHERE name='events_track'")
        db.execute("PRAGMA writable_schema=OFF")
    original = settings.database.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="incompatible definition"):
        initialize(settings)
    assert settings.database.read_bytes() == original
    with connection(settings) as db:
        assert db.execute("SELECT id FROM jobs").fetchone()[0] == "keep"


@pytest.mark.parametrize("left,right", [
    ("CHECK(status IN ('QUEUED'))", "CHECK(status IN ('queued'))"),
    ("CHECK(x = 'a  b')", "CHECK(x = 'a b')"),
    ('CREATE TABLE "Gate"(x)', 'CREATE TABLE "gate"(x)'),
    ("CHECK(x = 'it''s')", "CHECK(x = 'ITS')"),
])
def test_canonical_sql_preserves_quoted_semantics(left, right):
    assert _canonical_sql(left) != _canonical_sql(right)


def test_canonical_sql_accepts_only_safe_external_whitespace_changes():
    assert _canonical_sql("CREATE   TABLE x ( a INTEGER )") == _canonical_sql(
        "CREATE TABLE x (\n a INTEGER\n)"
    )
    assert _canonical_sql("CREATE TABLE `Gate`(x)") != _canonical_sql("CREATE TABLE `gate`(x)")
    assert _canonical_sql("CREATE TABLE [Gate](x)") != _canonical_sql("CREATE TABLE [gate](x)")


def test_incident_consistency_trigger(db):
    job(db)
    with pytest.raises(sqlite3.IntegrityError, match="inconsistent"):
        incident(db, score=100)
    with pytest.raises(sqlite3.IntegrityError, match="inconsistent"):
        db.execute("""INSERT INTO incidents(job_id,incident_id,source_video,track_id,geometry_id,event_type,
            first_frame,latest_frame,first_timestamp_seconds,latest_timestamp_seconds,
            priority_score,severity,explanation,triggered_rule_ids_json,evidence_refs_json,observation_count)
            VALUES ('a','wrong','other.mp4',7,'gate','ZONE_ENTRY',4,9,0.12,0.32,
                    60,'HIGH','entry','[\"rule\"]','[]',2)""")
