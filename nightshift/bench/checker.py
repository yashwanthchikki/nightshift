"""Run queries safely and compare their results."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .schema import open_readonly

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE}


@dataclass
class Result:
    rows: frozenset | None  # None means the query failed
    error: str = ""
    tables: tuple[str, ...] = ()  # tables that the query reads


def execute(path: str | Path, sql: str, timeout: float = 30.0, max_rows: int = 1_000_000) -> Result:
    """Run one query that can only read. Anything else is refused."""
    conn = open_readonly(path)
    seen: set[str] = set()

    def authorise(action, first, *_):
        if action not in _ALLOWED:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and first:
            seen.add(first)
        return sqlite3.SQLITE_OK

    deadline = time.monotonic() + timeout
    try:
        real = {name for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        conn.set_authorizer(authorise)
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        rows = set()
        for i, row in enumerate(conn.execute(sql)):
            if i >= max_rows:
                return Result(None, f"more than {max_rows} rows")
            rows.add(row)
        return Result(frozenset(rows), tables=tuple(sorted(seen & real)))
    except (sqlite3.Error, sqlite3.Warning, ValueError, UnicodeError) as e:
        late = time.monotonic() > deadline
        return Result(None, f"timed out after {timeout:g}s" if late else f"{type(e).__name__}: {e}")
    finally:
        conn.close()


class Checker:
    """Compares a query with the correct one.

    Results match when they hold the same set of rows. Order and repeated rows are ignored.
    """

    def __init__(self, databases: dict[str, Path], timeout: float = 30.0):
        self.databases = databases
        self.timeout = timeout
        self._gold: dict[tuple[str, str], Result] = {}

    def gold(self, db_id: str, sql: str) -> Result:
        key = (db_id, sql)
        if key not in self._gold:
            self._gold[key] = execute(self.databases[db_id], sql, self.timeout)
        return self._gold[key]

    def check(self, db_id: str, sql: str, gold_db_id: str, gold_sql: str) -> dict:
        gold = self.gold(gold_db_id, gold_sql)
        if gold.rows is None:
            # Not the agent's fault, so this question must not count either way.
            return {"correct": None, "error": f"correct query failed: {gold.error}"}
        got = execute(self.databases[db_id], sql, self.timeout)
        return {
            "correct": db_id == gold_db_id and got.rows is not None and got.rows == gold.rows,
            "error": got.error,
            "gold_tables": [f"{gold_db_id}.{t}" for t in gold.tables],
            "used_tables": [f"{db_id}.{t}" for t in got.tables],
            # Right rows from the wrong tables are usually luck. Replay does not count them as a fix.
            "same_tables": db_id == gold_db_id and got.tables == gold.tables,
            # An empty or one-value answer is easy to match by luck.
            "easy_to_match": len(gold.rows) == 0 or gold.rows in ({(0,)}, {(None,)}),
        }
