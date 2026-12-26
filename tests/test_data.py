import json
import sqlite3

from nightshift.bench.data import Question, load_bird, make_splits


def q(i, text=None, sql=None, db="a"):
    return Question(str(i), db, text or f"question {i}", "", sql or f"SELECT {i}")


def test_no_overlap_between_sets():
    dev = [q(i) for i in range(100)]
    final = [q(0), q(900, text="Question 1!"), q(901, sql="select 2")]
    s = make_splits(dev, final)
    assert not {"0", "1", "2"} & {x.id for x in s["learn"] + s["gate"]}
    assert len(s["learn"]) + len(s["gate"]) == 97
    assert len(s["gate"]) == 19


def test_questions_sharing_a_query_stay_together():
    dev = [q(i, sql=f"SELECT {i // 5}") for i in range(100)]
    s = make_splits(dev, [])
    assert s["gate"] and s["learn"]
    assert not {x.sql for x in s["learn"]} & {x.sql for x in s["gate"]}


def test_split_is_the_same_every_time_and_follows_the_seed():
    dev = [q(i, db="ab"[i % 2]) for i in range(100)]
    ids = lambda seed: [x.id for x in make_splits(dev, [], seed)["gate"]]
    assert ids(0) == ids(0) != ids(1)


def test_bird_folders(tmp_path):
    db = tmp_path / "dev/dev_1/dev_databases/a/a.sqlite"
    db.parent.mkdir(parents=True)
    sqlite3.connect(db).close()
    rows = [{"question_id": i, "db_id": "a", "question": f"q {i}", "evidence": None,
             "SQL": f"SELECT {i}", "difficulty": "simple"} for i in range(10)]
    (tmp_path / "dev/dev_1/dev.json").write_text(json.dumps(rows))
    (tmp_path / "mini/x").mkdir(parents=True)
    (tmp_path / "mini/x/mini_dev_sqlite.json").write_text(json.dumps(rows[:4]))
    data = load_bird(str(tmp_path / "dev"), str(tmp_path / "mini"))
    assert data.databases == {"a": db}
    assert [len(data.splits[k]) for k in ("learn", "gate", "final")] == [5, 1, 4]
