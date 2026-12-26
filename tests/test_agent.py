import json

import pytest

from nightshift.agent import Agent
from nightshift.agent.log import Run, RunLog
from nightshift.agent.model import ModelError, ToyModel
from nightshift.agent.workflow import clean_sql
from nightshift.bench.schema import read_tables
from nightshift.bench.toy import build_toy
from nightshift.run import run_benchmark


@pytest.fixture
def agent(tmp_path):
    return Agent(ToyModel(), read_tables(build_toy(str(tmp_path)).databases), max_tables=2)


def config(tmp_path):
    return {"data": {"kind": "toy", "folder": str(tmp_path / "db")}, "model": {"kind": "toy"},
            "agent": {"max_tables": 2}}


def without_times(run):
    raw = json.loads(run.to_json())
    del raw["run_id"], raw["time"]
    for d in raw["decisions"]:
        d.pop("seconds")
    return raw


@pytest.mark.parametrize("text,sql", [
    ("```sql\nSELECT 1;\n```", "SELECT 1"),
    ("Here you go:\nSELECT a FROM b", "SELECT a FROM b"),
    ("<think>SELECT bad</think>WITH x AS (SELECT 1) SELECT * FROM x;",
     "WITH x AS (SELECT 1) SELECT * FROM x"),
    ("```\nSELECT 2", "SELECT 2"),
    ("Done with a join: SELECT 3", "SELECT 3"),
    ("no idea", "no idea")])
def test_clean_sql(text, sql):
    assert clean_sql(text) == sql


def test_every_decision_is_logged_and_survives_saving(agent, tmp_path):
    run = agent.run("How many orders are there in Pune?", question_id="1")
    assert [d.node for d in run.decisions] == ["router", "table_picker", "sql_writer"]
    picker = run.decision("table_picker")
    assert len(picker.options) == len(picker.scores) == 6 and picker.prompt
    log = RunLog(tmp_path / "runs.jsonl")
    log.append(run)
    assert log.read() == [run]


def test_forcing_one_node_changes_what_follows(agent):
    q = "How many past orders are there in Delhi?"
    wrong = agent.run(q)
    fixed = agent.run(q, force={"table_picker": ["shop.orders_archive"]})
    assert "FROM orders " in wrong.sql and "FROM orders_archive " in fixed.sql
    assert fixed.decision("table_picker").forced and not fixed.decision("sql_writer").forced


def test_forcing_the_router_adds_the_planner(agent):
    run = agent.run("How many orders are there in Pune?", force={"router": "decompose"})
    assert [d.node for d in run.decisions] == ["router", "table_picker", "planner", "sql_writer"]
    assert run.decision("planner").output.strip() in run.decision("sql_writer").prompt


@pytest.mark.parametrize("force", [
    {"nope": 1}, {"table_picker": ["shop.nope"]}, {"table_picker": []},
    {"table_picker": ["shop.orders", "library.loans"]}])
def test_impossible_forced_choices_are_refused(agent, force):
    with pytest.raises(ValueError):
        agent.run("How many orders are there in Pune?", force=force)


def test_same_run_twice_gives_the_same_log(tmp_path):
    logs = []
    for name in ("a", "b"):
        run_benchmark(config(tmp_path), "learn", tmp_path / name)
        logs.append([without_times(r) for r in RunLog(tmp_path / name / "runs.jsonl").read()])
    assert logs[0] == logs[1] and len(logs[0]) == 7


def test_a_killed_run_carries_on(tmp_path):
    full = run_benchmark(config(tmp_path), "learn", tmp_path / "full")
    run_benchmark(config(tmp_path), "learn", tmp_path / "cut", limit=3)
    path = tmp_path / "cut/runs.jsonl"
    path.write_bytes(path.read_bytes()[:-20])  # killed while writing the third line
    again = run_benchmark(config(tmp_path), "learn", tmp_path / "cut")
    assert len(path.read_text().splitlines()) == 7
    assert all(again[k] == full[k] for k in full if k != "seconds_per_question")


def test_changed_settings_cannot_mix_with_an_old_run(tmp_path):
    run_benchmark(config(tmp_path), "learn", tmp_path / "x")
    with pytest.raises(SystemExit):
        run_benchmark(config(tmp_path) | {"agent": {"max_tables": 1}}, "learn", tmp_path / "x")


def test_final_set_is_locked(tmp_path):
    with pytest.raises(SystemExit):
        run_benchmark(config(tmp_path), "final", tmp_path / "x")


def test_one_bad_question_does_not_stop_the_night(tmp_path, monkeypatch):
    original = ToyModel.write

    def write(self, prompt, limit, length=None):
        if "refunds in Pune" in prompt:
            raise ModelError("out of GPU memory")
        return original(self, prompt, limit, length)

    monkeypatch.setattr(ToyModel, "write", write)
    summary = run_benchmark(config(tmp_path), "learn", tmp_path / "x")
    assert summary["questions"] == 7 and summary["errors"] == {"model": 1}


@pytest.mark.parametrize("text", ["word " * 500, "ship" * 900, "\u091c\u0939\u093e\u091c " * 300])
def test_server_question_is_cut_to_size(text):
    from nightshift.agent.server import ServerModel
    m = ServerModel("m", "http://x/v1")
    short = m.shorten(text, 64)
    assert m.count(short) <= 64 and " ... " in short
    assert m.shorten("How many ships?", 64) == "How many ships?"


def test_long_question_is_cut_or_refused(tmp_path):
    tables = read_tables(build_toy(str(tmp_path)).databases)
    long = "How many orders " + "please " * 100 + "are there in Pune?"
    run = Agent(ToyModel(), tables, max_tables=2, question_tokens=32).run(long, "a hint " * 50)
    assert run.cut and not run.error and run.sql.endswith("city = 'Pune'")
    assert run.question == long  # the log keeps what was really asked
    run = Agent(ToyModel(), tables, question_tokens=32, too_long="refuse").run(long)
    assert "longer than 32" in run.error and not run.decisions
    run = Agent(ToyModel(), tables, question_tokens=32).run("How many orders are there in Pune?")
    assert not run.cut
