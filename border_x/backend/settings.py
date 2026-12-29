"""Trusted local settings. Constructing settings never creates directories."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


def _local(value: Path | str) -> Path:
    raw = os.fspath(value)
    if not raw.strip() or "\0" in raw or raw.startswith(("\\\\", "//")):
        raise ValueError("Expected a local path")
    path = Path(raw).expanduser()
    if os.name == "nt" and (":" in raw[len(Path(raw).drive):] or
                            (path.drive and not path.is_absolute())):
        raise ValueError("Ambiguous drive or alternate stream")
    resolved = path.resolve()
    if str(resolved).startswith("\\\\"):
        raise ValueError("Network paths are unsupported")
    return resolved


@dataclass(frozen=True)
class Settings:
    database: Path
    jobs: Path
    recordings: Path
    host: ClassVar[str] = "127.0.0.1"
    port: ClassVar[int] = 8000
    offline: ClassVar[bool] = True

    @classmethod
    def from_env(cls) -> "Settings":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "BORDER-X"
        root = _local(os.environ.get("BORDER_X_DATA_DIR", base))
        return cls(
            _local(os.environ.get("BORDER_X_DATABASE", root / "database/border_x.sqlite3")),
            _local(os.environ.get("BORDER_X_JOBS_DIR", root / "jobs")),
            _local(os.environ.get("BORDER_X_RECORDINGS_DIR", root / "recordings")),
        )

    def __post_init__(self) -> None:
        for name in ("database", "jobs", "recordings"):
            object.__setattr__(self, name, _local(getattr(self, name)))
        db = self.database
        if db.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            raise ValueError("Expected a SQLite filename")
        if db.exists() and (not db.is_file() or db.stat().st_nlink != 1):
            raise ValueError("Database must be a private regular file")
        for root in (self.jobs, self.recordings, db.parent):
            if root.exists() and not root.is_dir():
                raise ValueError("Expected a directory")
        for root in (self.jobs, self.recordings):
            if db.is_relative_to(root) or root.is_relative_to(db):
                raise ValueError("Database and job or recording paths overlap")
        if self.jobs.is_relative_to(self.recordings) or self.recordings.is_relative_to(self.jobs):
            raise ValueError("Job outputs and recordings must be separate")

    def recording(self, name: str) -> Path:
        """Only accept relative, existing regular files inside the approved root."""
        if Path(name).anchor or ".." in Path(name).parts or ":" in name:
            raise ValueError("Expected a relative recording name")
        path = _local(self.recordings / name)
        if not path.is_relative_to(self.recordings) or not path.is_file():
            raise ValueError("Recording unavailable or outside approved root")
        if path.stat().st_nlink != 1:
            raise ValueError("Hard-linked recordings are unsupported")
        return path
