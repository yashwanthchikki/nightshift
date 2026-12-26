"""Signals about whether an answer was good.

The app sends each answer out with its run_id. When someone presses thumbs up or down, the
front end sends the run_id back and the backend calls:

    FeedbackLog("/volume/feedback.jsonl").add(run_id, good=False)

Many apps will never add buttons, so `judge_signals` also looks at what happened on its own.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .agent.log import Run


class FeedbackLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def add(self, run_id: str, good: bool) -> None:
        if not isinstance(good, bool):
            raise TypeError("good must be True or False")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": run_id, "good": good, "time": time.time()}) + "\n")

    def read(self) -> dict[str, bool]:
        """The latest vote for each run. People change their minds."""
        votes = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    vote = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut short by a crash
                votes[vote["run_id"]] = vote["good"]
        return votes


@dataclass
class Signal:
    good: bool | None  # None means we do not know. Silence is not approval.
    reason: str


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def judge_signals(runs: list[Run], votes: dict[str, bool], again_within: float = 300.0,
                  alike: float = 0.6) -> dict[str, Signal]:
    """Work out good, bad or unknown for each run. A person's vote always wins.

    This finds likely failures. It cannot say what the right answer was.
    """
    out = {}
    for i, run in enumerate(runs):
        if run.run_id in votes:
            out[run.run_id] = Signal(votes[run.run_id], "vote")
        elif run.error or run.result.get("error"):
            out[run.run_id] = Signal(False, "error")
        elif any(_asked_again(run, later, again_within, alike) for later in runs[i + 1:]):
            out[run.run_id] = Signal(False, "asked again")
        else:
            out[run.run_id] = Signal(None, "no signal")
    return out


def _asked_again(first: Run, later: Run, within: float, alike: float) -> bool:
    if not first.session or first.session != later.session:
        return False
    if not 0 <= later.time - first.time <= within:
        return False
    a, b = _words(first.question), _words(later.question)
    # The very same words may just be a double click or a page reload.
    return a != b and len(a & b) / max(1, len(a | b)) >= alike
