"""Run the agent on a set of questions.

    python -m nightshift.run configs/toy.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from .agent.log import Run, RunLog
from .agent.model import load_model
from .agent.workflow import Agent
from .bench.checker import Checker
from .bench.data import load_dataset
from .bench.schema import read_tables


def summarise(runs: list[Run]) -> dict:
    counted = [r for r in runs if r.result["correct"] is not None]
    n = len(counted)

    def share(k: float) -> float | None:
        return round(k / n, 4) if n else None

    def covers(r: Run) -> bool:
        picker = r.decision("table_picker")
        return (picker is not None and "gold_tables" in r.result
                and set(r.result["gold_tables"]) <= set(picker.output))

    errors = Counter(r.result["error"].split(":")[0] for r in counted if r.result["error"])
    return {
        "questions": n,
        "left_out": len(runs) - n,  # the benchmark's own query failed
        "correct": share(sum(r.result["correct"] for r in counted)),
        "right_database": share(sum(r.db_id == r.result["gold_db_id"] for r in counted)),
        "all_needed_tables_picked": share(sum(map(covers, counted))),
        "split_into_steps": share(sum(r.decision("planner") is not None for r in counted)),
        "questions_cut": sum(r.cut for r in counted),
        "prompt_tokens_per_question": share(sum(d.prompt_tokens for r in counted for d in r.decisions)),
        "seconds_per_question": share(sum(d.seconds for r in counted for d in r.decisions)),
        "errors": dict(errors.most_common()),
    }


def _commit() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], check=True, text=True,
                              capture_output=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def gold_judge(checker: Checker, questions: list) -> Callable[[Run], dict]:
    """Checks a run against the benchmark's correct query."""
    by_id = {q.id: q for q in questions}

    def judge(run: Run) -> dict:
        q = by_id[run.question_id]
        about = {"gold_db_id": q.db_id, "difficulty": q.difficulty}
        if run.error:
            return about | {"correct": False, "error": f"model: {run.error}"}
        return about | checker.check(run.db_id, run.sql, q.db_id, q.sql)

    return judge


def run_benchmark(config: dict, split: str, out: Path, limit: int | None = None,
                  max_hours: float | None = None) -> dict:
    """Answer the questions and log every run. Carries on from an earlier, unfinished run."""
    if split == "final" and not config.get("allow_final"):
        raise SystemExit("The final test set is used once, at the end. "
                         'Set "allow_final": true in the config when that time comes.')
    started = time.monotonic()
    fingerprint = hashlib.sha256(
        json.dumps([config, split], sort_keys=True).encode()).hexdigest()[:12]
    meta_path = out / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text())["fingerprint"] != fingerprint:
        raise SystemExit(f"{out} holds a run with different settings. Choose another --out.")

    data = load_dataset(config["data"])
    tables = read_tables(data.databases)
    agent = Agent(load_model(config["model"]), tables, **config.get("agent", {}))
    checker = Checker(data.databases, config.get("query_timeout", 30.0))

    out.mkdir(parents=True, exist_ok=True)
    if not meta_path.exists():
        meta_path.write_text(json.dumps({
            "fingerprint": fingerprint, "config": config, "split": split, "commit": _commit(),
            "python": platform.python_version(), "tables": len(tables),
            "fixed_lengths": agent.lengths,
            "split_sizes": {k: len(v) for k, v in data.splits.items()}}, indent=2))
        (out / "splits.json").write_text(json.dumps(
            {k: [q.id for q in v] for k, v in data.splits.items()}))

    log = RunLog(out / "runs.jsonl")
    done = {r.question_id: r for r in log.read()}
    questions = data.splits[split][:limit]
    judge = gold_judge(checker, questions)
    for i, q in enumerate(questions, 1):
        if q.id in done:
            continue
        if max_hours is not None and time.monotonic() - started > max_hours * 3600:
            print("Time limit reached. Run the same command again to carry on.")
            break
        run = agent.run(q.text, q.evidence, q.id)
        run.result = judge(run)
        log.append(run)
        done[q.id] = run
        if i % 20 == 0 or i == len(questions):
            print(f"{i}/{len(questions)}", flush=True)
    summary = summarise([done[q.id] for q in questions if q.id in done])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--split", default="learn", choices=["learn", "gate", "final"])
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--max-hours", type=float, help="stop cleanly after this long")
    p.add_argument("--out", type=Path, help="default: runs/<config name>-<split>")
    a = p.parse_args()
    out = a.out or Path("runs") / f"{a.config.stem}-{a.split}"
    print(json.dumps(run_benchmark(json.loads(a.config.read_text()), a.split, out,
                                   a.limit, a.max_hours), indent=2))


if __name__ == "__main__":
    main()
