import pytest

from nightshift.agent.log import Run
from nightshift.feedback import FeedbackLog, judge_signals


def run(i, text, t=0.0, session="s", **more):
    return Run("", text, run_id=str(i), time=t, session=session, **more)


def test_latest_vote_wins_and_a_cut_line_is_skipped(tmp_path):
    log = FeedbackLog(tmp_path / "f.jsonl")
    log.add("1", True)
    log.add("1", False)
    with log.path.open("a") as f:
        f.write('{"run_id": "2", "go')
    assert log.read() == {"1": False}
    with pytest.raises(TypeError):
        log.add("1", "yes")


def test_signals():
    runs = [
        run(1, "how many ships are near kochi", 0),
        run(2, "how many ships are near kochi today", 60),   # so 1 was probably wrong
        run(3, "list all ports", 100, error="out of memory"),
        run(4, "list every anchor", 200),
        run(5, "list every anchor", 201),                    # double click, says nothing
        run(6, "list every anchor type", 202, session="t"),  # someone else
        run(7, "list every anchor type", 9999),              # much later
    ]
    got = judge_signals(runs, {"2": True, "3": True})
    assert [got[str(i)].good for i in range(1, 8)] == [False, True, True, None, None, None, None]
    assert got["1"].reason == "asked again" and got["3"].reason == "vote"


def test_no_session_means_no_guessing():
    runs = [run(1, "count the ships now", 0, session=""), run(2, "count the ships", 1, session="")]
    assert judge_signals(runs, {})["1"].good is None
