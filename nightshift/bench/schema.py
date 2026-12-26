"""Read tables from SQLite files."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


def open_readonly(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    # Some BIRD databases contain text that is not valid UTF-8.
    conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    return conn


@dataclass(frozen=True)
class Table:
    db_id: str
    name: str
    columns: tuple[str, ...]
    ddl: str

    @property
    def key(self) -> str:
        return f"{self.db_id}.{self.name}"

    def summary(self, max_columns: int) -> str:
        shown = ", ".join(self.columns[:max_columns])
        more = len(self.columns) - max_columns
        return f"{self.key} ({shown}{f', and {more} more' if more > 0 else ''})"


def read_tables(databases: dict[str, Path]) -> list[Table]:
    """All tables from all databases, always in the same order."""
    tables = []
    for db_id in sorted(databases):
        conn = open_readonly(databases[db_id])
        try:
            rows = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
            for name, ddl in rows:
                columns = conn.execute("SELECT name FROM pragma_table_info(?)", (name,)).fetchall()
                tables.append(Table(db_id, name, tuple(c for (c,) in columns), ddl.strip() + ";"))
        finally:
            conn.close()
    return tables
