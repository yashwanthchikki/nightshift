"""Simpler ways to pick a node to blame. Replay has to beat these."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from ..agent.log import Run


def random_node(run: Run, seed: int = 0) -> str:
    return random.Random(f"{seed}:{run.run_id}").choice([d.node for d in run.decisions])


def most_common(truth: list[str]) -> str:
    """Always blame whichever node is at fault most often. It is told the answers, so it is a
    generous baseline."""
    return Counter(truth).most_common(1)[0][0]


class Average:
    """Average over many runs: a choice that often appears in failed runs gets the blame.

    Text is different every time, so all text from one node counts as one choice.
    """

    def __init__(self, runs: list[Run]):
        self.seen: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])  # [failed, total]
        for run in runs:
            for key in self._keys(run):
                self.seen[key][0] += not run.result["correct"]
                self.seen[key][1] += 1

    @staticmethod
    def _keys(run: Run) -> list[tuple]:
        return [(d.node, json.dumps(d.output) if d.kind == "choice" else "*")
                for d in run.decisions]

    def blame(self, run: Run) -> str:
        def rate(key: tuple) -> float:
            failed, total = self.seen[key]
            return (failed + 1) / (total + 2)  # one or two runs should not decide much

        return max(self._keys(run), key=rate)[0]
