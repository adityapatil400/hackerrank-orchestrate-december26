"""Read-only SQLite database manager with parameterized queries and safe error handling."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence


class DatabaseError(RuntimeError):
    """Raised when a SQLite database is missing, unreadable, or a query fails."""


class DatabaseManager:
    """Manages read-only SQLite connections and parameterized queries across dataset DBs."""

    REQUIRED_DBS: dict[str, str] = {
        "ads": "ads.sqlite",
        "case_scopes": "case_scopes.sqlite",
        "ad_limits": "ad_limits.sqlite",
        "delivery_report": "delivery_report.sqlite",
        "outcome_reports": "outcome_reports.sqlite",
        "secondary_reports": "secondary_reports.sqlite",
        "ab_tests": "ab_tests.sqlite",
        "video_segment_metrics": "video_segment_metrics.sqlite",
    }

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self._db_paths: dict[str, Path] = {
            name: self.dataset_dir / filename for name, filename in self.REQUIRED_DBS.items()
        }

    def get_db_path(self, db_name: str) -> Path:
        """Resolve and validate that the requested database file exists."""
        if db_name not in self._db_paths:
            raise DatabaseError(f"Unknown database identifier: '{db_name}'")
        path = self._db_paths[db_name]
        if not path.is_file():
            raise DatabaseError(f"Missing SQLite database file: {path}")
        return path

    def validate_all_databases(self) -> dict[str, Path]:
        """Verify all eight required SQLite database files exist on disk."""
        return {name: self.get_db_path(name) for name in self.REQUIRED_DBS}

    @contextmanager
    def connect(self, db_name: str) -> Iterator[sqlite3.Connection]:
        """Open a single SQLite database in strict read-only URI mode."""
        path = self.get_db_path(db_name).resolve()
        uri = f"{path.as_uri()}?mode=ro"
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            yield conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite error on '{db_name}' ({path}): {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    @contextmanager
    def connect_attached(self, db_names: Sequence[str] | None = None) -> Iterator[sqlite3.Connection]:
        """Open an in-memory coordinator connection with selected DBs attached read-only."""
        names = list(db_names) if db_names is not None else list(self.REQUIRED_DBS.keys())
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect("file::memory:?mode=memory", uri=True)
            conn.row_factory = sqlite3.Row
            for name in names:
                path = self.get_db_path(name).resolve()
                uri = f"{path.as_uri()}?mode=ro"
                # Alias names are validated against REQUIRED_DBS keys above.
                conn.execute(f'ATTACH DATABASE ? AS "{name}"', (uri,))
            conn.execute("PRAGMA query_only = ON;")
            yield conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite attached connection error: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def fetch_all(
        self,
        db_name: str,
        query: str,
        params: Sequence[Any] | dict[str, Any] = (),
    ) -> list[dict[str, Any]]:
        """Execute a parameterized SELECT query on a single DB and return dict rows."""
        with self.connect(db_name) as conn:
            try:
                cursor = conn.execute(query, params)
                return [dict(row) for row in cursor.fetchall()]
            except sqlite3.Error as exc:
                raise DatabaseError(f"Query failed on '{db_name}': {exc}") from exc

    def fetch_one(
        self,
        db_name: str,
        query: str,
        params: Sequence[Any] | dict[str, Any] = (),
    ) -> dict[str, Any] | None:
        """Execute a parameterized SELECT query on a single DB and return one row or None."""
        rows = self.fetch_all(db_name, query, params)
        return rows[0] if rows else None

    def fetch_all_attached(
        self,
        query: str,
        params: Sequence[Any] | dict[str, Any] = (),
        db_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a parameterized cross-database SELECT query across attached read-only DBs."""
        with self.connect_attached(db_names) as conn:
            try:
                cursor = conn.execute(query, params)
                return [dict(row) for row in cursor.fetchall()]
            except sqlite3.Error as exc:
                raise DatabaseError(f"Cross-DB query failed: {exc}") from exc
