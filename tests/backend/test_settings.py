from pathlib import Path

import pytest

from border_x.backend.settings import Settings


def test_environment(tmp_path, monkeypatch):
    for key in ("DATABASE", "RECORDINGS_DIR", "JOBS_DIR"):
        monkeypatch.delenv("BORDER_X_" + key, raising=False)
    monkeypatch.setenv("BORDER_X_DATA_DIR", str(tmp_path / "data"))
    config = Settings.from_env()
    assert config.host == "127.0.0.1" and config.port == 8000 and config.offline
    assert config.database == tmp_path / "data/database/border_x.sqlite3"
    assert not config.database.parent.exists()
    monkeypatch.setenv("BORDER_X_DATABASE", str(tmp_path / "local.db"))
    monkeypatch.setenv("BORDER_X_JOBS_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("BORDER_X_RECORDINGS_DIR", str(tmp_path / "inputs"))
    assert Settings.from_env() == Settings(tmp_path / "local.db", tmp_path / "outputs",
                                          tmp_path / "inputs")
    monkeypatch.setenv("BORDER_X_JOBS_DIR", "")
    with pytest.raises(ValueError):
        Settings.from_env()


@pytest.mark.parametrize("database,jobs,recordings", [
    ("in/data.db", "out", "in"),
    ("out/data.db", "out", "in"),
    ("data.db", "in/out", "in"),
    ("data.db", "out", "out/in"),
    ("data.db", "x/../in", "in"),
    ("file.mp4", "out", "in"),
])
def test_invalid_layout(tmp_path, database, jobs, recordings):
    with pytest.raises(ValueError):
        Settings(tmp_path / database, tmp_path / jobs, tmp_path / recordings)


def test_recording_boundary(tmp_path):
    config = Settings(tmp_path / "data.db", tmp_path / "jobs", tmp_path / "in")
    config.recordings.mkdir()
    recording = config.recordings / "sample.mp4"
    recording.touch()
    assert config.recording("sample.mp4") == recording
    external = tmp_path / "other.mp4"
    external.touch()
    for name in ("../other.mp4", str(external), str(recording), "sample.mp4:ads",
                 "missing.mp4", ".", "https://example.com/file", r"\\host\share\file"):
        with pytest.raises(ValueError):
            config.recording(name)
    with pytest.raises(ValueError):
        Settings(tmp_path / "data.db", recording, tmp_path / "other")


def test_resolved_escape(tmp_path, monkeypatch):
    config = Settings(tmp_path / "data.db", tmp_path / "jobs", tmp_path / "in")
    external = tmp_path / "other.mp4"
    external.touch()
    monkeypatch.setattr(Path, "resolve", lambda self: external)
    with pytest.raises(ValueError):
        config.recording("link.mp4")
