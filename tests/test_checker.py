import sqlite3

import pytest

from nightshift.bench.checker import Checker, execute
from nightshift.bench.toy import build_toy


@pytest.fixture
def dbs(tmp_path):
    return build_toy(str(tmp_path)).databases


def test_order_and_repeats_do_not_matter(dbs):
    a = "SELECT city FROM orders ORDER BY city"
    b = "SELECT DISTINCT city FROM orders ORDER BY city DESC"
    assert Checker(dbs).check("shop", b, "shop", a)["correct"] is True


def test_right_rows_from_the_wrong_database_are_wrong(dbs):
    assert Checker(dbs).check("library", "SELECT 1", "shop", "SELECT 1")["correct"] is False


@pytest.mark.parametrize("sql", [
    "DELETE FROM orders", "DROP TABLE orders", "ATTACH 'new.db' AS x", "PRAGMA user_version = 3",
    "SELECT 1; SELECT 2", "", "not sql", "SELECT load_extension('x')"])
def test_unsafe_or_broken_queries_fail_quietly(dbs, sql):
    before = dbs["shop"].read_bytes()
    result = execute(dbs["shop"], sql)
    # An empty string is not an error in SQLite, but it returns nothing.
    assert result.rows is None or result.rows == frozenset()
    assert dbs["shop"].read_bytes() == before


def test_endless_query_is_stopped(dbs):
    sql = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    assert "timed out" in execute(dbs["shop"], sql, timeout=0.2).error


def test_tables_read_are_the_real_ones(dbs):
    sql = "WITH big AS (SELECT * FROM orders) SELECT COUNT(*) FROM big b JOIN refunds r ON r.order_id = b.id"
    assert execute(dbs["shop"], sql).tables == ("orders", "refunds")


def test_broken_gold_query_is_left_out(dbs):
    assert Checker(dbs).check("shop", "SELECT 1", "shop", "SELECT nope")["correct"] is None


def test_bad_text_does_not_crash(tmp_path):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE t (a TEXT); INSERT INTO t VALUES (CAST(x'ff41' AS TEXT));")
    conn.close()
    assert execute(path, "SELECT a FROM t").rows == {("\ufffdA",)}
