"""What the agent records. Everything replay needs later must be in here."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Decision:
    """One choice made by one node."""

    node: str
    kind: str  # "choice" (picked from a fixed list) or "text" (written by the model)
    output: Any
    options: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)  # same order as options
    forced: bool = False  # set from outside, not made by the model
    prompt: str = ""
    prompt_tokens: int = 0  # without padding
    length: int = 0  # fixed input length, padding included. 0 = not fixed
    output_tokens: int = 0
    seconds: float = 0.0


@dataclass
class Run:
    """One question, from start to finish."""

    question_id: str
    question: str
    evidence: str = ""
    decisions: list[Decision] = field(default_factory=list)
    db_id: str = ""  # database the agent chose, not the correct one
    sql: str = ""
    error: str = ""  # the model could not finish this question
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)  # sent out with the answer
    session: str = ""  # which conversation it belongs to, if the app has one
    time: float = field(default_factory=time.time)
    cut: bool = False  # the question or hint was too long and lost its middle
    result: dict[str, Any] = field(default_factory=dict)  # filled in by the checker

    def decision(self, node: str) -> Decision | None:
        return next((d for d in self.decisions if d.node == node), None)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Run":
        raw = json.loads(line)
        raw["decisions"] = [Decision(**d) for d in raw["decisions"]]
        return cls(**raw)


class RunLog:
    """One JSON line per run. Safe to stop at any point and carry on later."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> list[Run]:
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            # The last session was killed part-way through a line. Drop that line.
            data = data[: data.rfind(b"\n") + 1]
            self.path.write_bytes(data)
        return [Run.from_json(line) for line in data.decode("utf-8").split("\n") if line]

    def append(self, run: Run) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(run.to_json() + "\n")
            f.flush()
            os.fsync(f.fileno())
