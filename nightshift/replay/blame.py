"""Find the node that caused a failure, by changing one decision at a time and running again.

This file knows nothing about SQL. It needs three things from outside:
    rerun(run, force)        answer the same question with some decisions fixed
    alternatives(run, node)  other decisions that node could have made
    judge(run)               True if the answer is right, False if wrong, None if nobody can tell
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..agent.log import Run

BLAMED = "blamed"        # changing exactly one node fixed the run
UNCLEAR = "unclear"      # changing any of several nodes fixed it
NO_FIX = "no_fix"        # no single change fixed it
UNSTABLE = "unstable"    # it passed when run again with nothing changed
NO_JUDGE = "no_judge"    # nobody can tell if this answer is right


@dataclass
class Verdict:
    run_id: str
    question_id: str
    status: str
    node: str = ""     # set only when status is "blamed"
    wrong: Any = None  # what the node decided
    right: Any = None  # the change that fixed the run
    fixes: dict[str, Any] = field(default_factory=dict)  # first fix found at each node
    tried: dict[str, int] = field(default_factory=dict)  # changes tested at each node
    seconds: float = 0.0


def find_blame(run: Run, rerun: Callable[[Run, dict], Run],
               alternatives: Callable[[Run, str], Iterable[Any]],
               judge: Callable[[Run], bool | None]) -> Verdict:
    """Only a run where exactly one node can fix the failure gets a blamed node.

    Everything else is left alone, so that nothing is trained on a guess.
    """
    start = time.perf_counter()
    verdict = Verdict(run.run_id, run.question_id, NO_FIX)

    def done(status: str) -> Verdict:
        verdict.status = status
        verdict.seconds = time.perf_counter() - start
        return verdict

    again = judge(rerun(run, {}))
    if again is None:
        return done(NO_JUDGE)
    if again:
        return done(UNSTABLE)

    kept: dict[str, Any] = {}  # decisions made before the node being tested
    for decision in run.decisions:
        node = decision.node
        verdict.tried[node] = 0
        for option in alternatives(run, node):
            verdict.tried[node] += 1
            if judge(rerun(run, {**kept, node: option})):
                verdict.fixes[node] = option
                break
        kept[node] = decision.output

    if not verdict.fixes:
        return done(NO_FIX)
    if len(verdict.fixes) > 1:
        return done(UNCLEAR)
    verdict.node, verdict.right = next(iter(verdict.fixes.items()))
    verdict.wrong = run.decision(verdict.node).output
    return done(BLAMED)
