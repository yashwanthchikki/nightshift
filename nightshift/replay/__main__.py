"""Find the node to blame for each failure in a finished run.

    python -m nightshift.replay runs/toy-learn
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..agent.log import Run, RunLog
from ..agent.model import load_model
from ..agent.workflow import Agent
from ..bench.checker import Checker
from ..bench.data import load_dataset
from ..bench.schema import read_tables
from ..run import gold_judge
from .baselines import Average, most_common, random_node
from .blame import BLAMED, Verdict, find_blame
from .planted import plant, with_fault


def score_planted(truth: list[str], runs: list[Run], verdicts: list[Verdict],
                  history: list[Run]) -> dict:
    """How often each method names the node that we broke."""
    n = len(truth)
    if not n:
        return {"cases": 0}
    average = Average(history + runs)
    common = most_common(truth)

    def share(hits) -> float:
        return round(sum(hits) / n, 4)

    named = [v.status == BLAMED for v in verdicts]
    hits = [v.node == t for v, t in zip(verdicts, truth)]
    return {
        "cases": n,
        "per_node": dict(Counter(truth)),
        "replay_right": share(hits),
        "replay_wrong": share(a and not h for a, h in zip(named, hits)),
        "replay_would_not_say": share(not a for a in named),
        "random_right": share(random_node(r) == t for r, t in zip(runs, truth)),
        "most_common_right": share(common == t for t in truth),
        "average_right": share(average.blame(r) == t for r, t in zip(runs, truth)),
    }


def score_natural(runs: list[Run], verdicts: list[Verdict]) -> dict:
    """Real failures. Only one kind can be checked: a needed table was never picked.

    Take care with that check. A fix must read the right tables, so the SQL writer cannot fix a
    run that never had them. It shows how often the picker's mistake is found, not that the
    method avoids blaming the writer.
    """
    out = {"failures": len(runs), "status": dict(Counter(v.status for v in verdicts)),
           "blamed": dict(Counter(v.node for v in verdicts if v.node))}
    known = [(v, set(r.result["gold_tables"]) <= set(r.decision("table_picker").output))
             for r, v in zip(runs, verdicts) if r.result.get("gold_tables")]
    missing = [v for v, had_all in known if not had_all]
    had = [v for v, had_all in known if had_all]
    out["needed_table_missing"] = {
        "failures": len(missing), "blamed_table_picker": sum(v.node == "table_picker" for v in missing),
        "blamed_another_node": sum(v.node not in ("", "table_picker") for v in missing)}
    out["had_every_table"] = {
        "failures": len(had), "blamed_table_picker": sum(v.node == "table_picker" for v in had),
        "blamed_another_node": sum(v.node not in ("", "table_picker") for v in had)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="folder made by nightshift.run")
    p.add_argument("--tries", type=int, default=5, help="changes to test at each node")
    p.add_argument("--planted", type=int, default=0,
                   help="also plant mistakes in up to N correct runs, to measure accuracy")
    p.add_argument("--limit", type=int, help="only the first N failures")
    p.add_argument("--max-hours", type=float, help="stop cleanly after this long")
    a = p.parse_args()

    meta = json.loads((a.run / "meta.json").read_text())
    config = meta["config"]
    data = load_dataset(config["data"])
    agent = Agent(load_model(config["model"]), read_tables(data.databases), **config.get("agent", {}))
    judge = gold_judge(Checker(data.databases, config.get("query_timeout", 30.0)),
                       data.splits[meta["split"]])
    runs = RunLog(a.run / "runs.jsonl").read()
    failed = [r for r in runs if r.result["correct"] is False and not r.error
              and not r.result.get("easy_to_match")][: a.limit]
    correct = [r for r in runs if r.result["correct"] and not r.result.get("easy_to_match")]
    started = time.monotonic()

    share = 1.0  # how much of the time may be used so far

    def in_time() -> bool:
        return a.max_hours is None or time.monotonic() - started < share * a.max_hours * 3600

    def alternatives(run, node):
        return agent.alternatives(run, node, a.tries)

    def fixed(run: Run) -> bool | None:
        result = judge(run)
        return result["correct"] and result["same_tables"]

    def blame_all(cases: list[Run], path: Path, tag: str) -> list[Verdict]:
        """Carries on from an earlier session, because replay on a real model is slow."""
        done = {}
        if path.exists():
            text = path.read_text(encoding="utf-8")
            whole = text[: text.rfind("\n") + 1]
            path.write_text(whole, encoding="utf-8")
            done = {v["run_id"]: Verdict(**v) for v in map(json.loads, whole.splitlines())
                    if v.pop("tries") == a.tries}
        out = []
        for i, run in enumerate(cases, 1):
            if run.run_id not in done:
                if not in_time():
                    print("Time limit reached. Run the same command again to carry on.")
                    break
                node = run.result.get("planted_at")
                rerun = with_fault(agent.rerun, node, run.decision(node).output) if node else agent.rerun
                v = find_blame(run, rerun, alternatives, fixed)
                done[run.run_id] = v
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(v) | {"tries": a.tries}, ensure_ascii=False) + "\n")
            out.append(done[run.run_id])
            if i % 10 == 0 or i == len(cases):
                print(f"{tag} {i}/{len(cases)}", flush=True)
        return out

    report: dict = {}
    spent: list[float] = []
    if a.planted:
        # These go first and get at most half the time. Real failures can take many hours, and
        # would otherwise leave no time to measure how accurate replay is.
        share = 0.5
        # Planted runs are saved, so that a second session tests the same ones.
        log = RunLog(a.run / "planted.jsonl")
        planted = log.read()
        ready = {(r.question_id, r.result["planted_at"]) for r in planted}
        for run in correct[: a.planted]:
            for node in [d.node for d in run.decisions]:
                if (run.question_id, node) in ready or not in_time():
                    continue
                broken = plant(run, node, agent.rerun, alternatives, judge)
                if broken:
                    broken.result["planted_at"] = node
                    log.append(broken)
                    planted.append(broken)
        found = blame_all(planted, a.run / "planted_blame.jsonl", "planted")
        planted = planted[: len(found)]
        report["planted"] = score_planted([r.result["planted_at"] for r in planted], planted,
                                          found, runs)
        spent += [v.seconds for v in found]
        share = 1.0

    verdicts = blame_all(failed, a.run / "blame.jsonl", "failures")
    report["natural"] = score_natural(failed[: len(verdicts)], verdicts)
    spent += [v.seconds for v in verdicts]
    report["seconds_per_failure"] = round(sum(spent) / len(spent), 3) if spent else None
    (a.run / "blame_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
