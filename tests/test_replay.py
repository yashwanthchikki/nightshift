import json
import subprocess
import sys

import pytest

from nightshift.agent.log import Decision, Run
from nightshift.replay import find_blame
from nightshift.replay.baselines import Average
from nightshift.run import run_benchmark

RIGHT = {"a": 1, "b": 1}


def make(a, b):
    return Run("q", "?", decisions=[Decision("a", "choice", a), Decision("b", "choice", b)])


def workflow(bad, options=(1,), unknown=False):
    """A two-node workflow. `bad` holds each node's usual decision."""
    def rerun(run, force):
        got = {**bad, **force}
        return make(got["a"], got["b"])

    def judge(run):
        return None if unknown else {d.node: d.output for d in run.decisions} == RIGHT

    return find_blame(make(bad["a"], bad["b"]), rerun, lambda run, node: options, judge)


def test_one_bad_node_is_blamed():
    v = workflow({"a": 1, "b": 0})
    assert (v.status, v.node, v.wrong, v.right) == ("blamed", "b", 0, 1)


def test_two_bad_nodes_cannot_be_fixed_by_one_change():
    v = workflow({"a": 0, "b": 0})
    assert (v.status, v.node) == ("no_fix", "")


def test_when_either_node_could_fix_it_nobody_is_blamed():
    either = lambda run: any(d.output == 1 for d in run.decisions)
    v = find_blame(make(0, 0), lambda r, f: make(f.get("a", 0), f.get("b", 0)), lambda r, n: [1], either)
    assert (v.status, v.node, set(v.fixes)) == ("unclear", "", {"a", "b"})


def test_a_failure_that_goes_away_is_not_blamed():
    v = find_blame(make(0, 1), lambda r, f: make(1, 1), lambda r, n: [1], lambda r: r.decisions[0].output == 1)
    assert v.status == "unstable" and not v.tried


def test_no_way_to_judge_means_no_blame():
    assert workflow({"a": 0, "b": 1}, unknown=True).status == "no_judge"


def test_average_finds_a_choice_that_keeps_failing():
    runs = [make(1, 1) for _ in range(9)] + [make(1, 2) for _ in range(9)]
    for i, r in enumerate(runs):
        r.result = {"correct": i < 9}
    assert Average(runs).blame(runs[-1]) == "b"


def test_whole_command_on_the_toy_and_carrying_on(tmp_path):
    config = {"data": {"kind": "toy", "folder": str(tmp_path / "db")}, "model": {"kind": "toy"},
              "agent": {"max_tables": 2}}
    out = tmp_path / "out"
    run_benchmark(config, "learn", out)

    def replay():
        done = subprocess.run([sys.executable, "-m", "nightshift.replay", str(out), "--planted", "10"],
                              check=True, capture_output=True, text=True)
        # Real failures can use up all the time, so the planted ones must come first.
        assert done.stdout.index("planted 10/10") < done.stdout.index("failures 2/2")
        return json.loads((out / "blame_summary.json").read_text())

    first = replay()
    assert first["natural"]["blamed"] == {"table_picker": 2}
    assert first["planted"]["cases"] == 10
    assert first["planted"]["replay_right"] == 1.0 and first["planted"]["replay_wrong"] == 0.0
    path = out / "blame.jsonl"
    path.write_bytes(path.read_bytes()[:-15])  # killed while writing
    assert replay()["natural"] == first["natural"]
    assert len(path.read_text().splitlines()) == 2


def test_lucky_rows_from_the_wrong_table_are_marked(tmp_path):
    from nightshift.bench.checker import Checker
    from nightshift.bench.toy import build_toy
    lucky = Checker(build_toy(str(tmp_path)).databases).check(
        "shop", "SELECT COUNT(*) FROM orders",
        "shop", "SELECT COUNT(*) FROM orders_archive WHERE city = 'Delhi'")
    assert lucky["correct"] and not lucky["same_tables"]
