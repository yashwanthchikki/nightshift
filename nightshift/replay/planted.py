"""Test replay on mistakes that we planted, so the right answer is known.

Take a run that was correct and break one node, so that it makes the same wrong decision every
time it runs. Then see whether replay can find that node.

The fault has to stay. If it went away on a second run, replay would rightly call it unstable.

This shows that the method works as designed. It is easier than real life, because the correct
decision is known to exist and is often the first one tried.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Iterable

from ..agent.log import Run


def with_fault(rerun: Callable[[Run, dict], Run], node: str, decision: Any):
    """An agent whose `node` always makes the same wrong decision, unless replay overrides it."""
    return lambda run, force: rerun(run, {node: decision, **force})


def plant(run: Run, node: str, rerun: Callable[[Run, dict], Run],
          alternatives: Callable[[Run, str], Iterable[Any]],
          judge: Callable[[Run], dict]) -> Run | None:
    """Return a failed run with its mistake at `node`, or None if no change there breaks it."""
    kept: dict[str, Any] = {}
    for decision in run.decisions:
        if decision.node == node:
            break
        kept[decision.node] = decision.output
    for option in alternatives(run, node):
        broken = rerun(run, {**kept, node: option})  # what comes after runs as normal
        broken.result = judge(broken)
        if broken.result["correct"] is False and not broken.error:
            # Put back the scores and prompts, so the log looks like an ordinary run.
            originals = {d.node: d for d in run.decisions}
            broken.decisions = [
                replace(originals[d.node], output=d.output) if d.forced else d
                for d in broken.decisions]
            return broken
    return None
