"""Questions, and how they are split into learning, gate and final test sets."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    db_id: str
    text: str
    evidence: str
    sql: str
    difficulty: str = ""


@dataclass
class Dataset:
    databases: dict[str, Path]
    splits: dict[str, list[Question]]


def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def make_splits(dev: list[Question], final: list[Question], seed: int = 0,
                gate_share: float = 0.2) -> dict[str, list[Question]]:
    """Keep the final test apart, then hold out a fixed gate set from every database.

    Questions that share their wording or their correct query always stay on the same side.
    """
    ids = {q.id for q in final}
    words = {(q.db_id, _plain(q.text)) for q in final}
    queries = {(q.db_id, _plain(q.sql)) for q in final}
    rest = [q for q in dev if q.id not in ids and (q.db_id, _plain(q.text)) not in words
            and (q.db_id, _plain(q.sql)) not in queries]

    # Join questions that share wording or a query into one group.
    parent = {q.id: q.id for q in rest}

    def root(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    first: dict[tuple, str] = {}
    for q in rest:
        for key in (("text", q.db_id, _plain(q.text)), ("sql", q.db_id, _plain(q.sql))):
            parent[root(q.id)] = root(first.setdefault(key, q.id))

    groups: dict[str, dict[str, list[Question]]] = {}
    for q in rest:
        groups.setdefault(q.db_id, {}).setdefault(root(q.id), []).append(q)

    def order(name: str) -> str:
        return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()

    gate: set[str] = set()
    for db_groups in groups.values():
        target = round(gate_share * sum(map(len, db_groups.values())))
        taken = 0
        for name in sorted(db_groups, key=order):
            if taken >= target:
                break
            gate.update(q.id for q in db_groups[name])
            taken += len(db_groups[name])
    # Mix the databases, as a normal day of questions would.
    learn = sorted((q for q in rest if q.id not in gate), key=lambda q: order(q.id))
    return {"learn": learn, "gate": [q for q in rest if q.id in gate], "final": list(final)}


def _find(root: Path, pattern: str) -> Path:
    found = sorted(p for p in root.rglob(pattern) if "__MACOSX" not in p.parts)
    if not found:
        raise FileNotFoundError(f"no {pattern} under {root}")
    return found[0]


def _read_questions(path: Path) -> list[Question]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Question(str(q["question_id"]), q["db_id"], q["question"], q.get("evidence") or "",
                     q["SQL"], q.get("difficulty", "")) for q in raw]


def load_bird(dev_dir: str, mini_dev_dir: str, seed: int = 0) -> Dataset:
    """Load the unzipped BIRD dev and Mini-Dev folders, wherever the files sit inside them."""
    dev = _read_questions(_find(Path(dev_dir), "dev.json"))
    final = _read_questions(_find(Path(mini_dev_dir), "mini_dev_sqlite.json"))
    databases = {}
    for db_id in sorted({q.db_id for q in dev + final}):
        databases[db_id] = _find(Path(dev_dir), f"{db_id}/{db_id}.sqlite")
    return Dataset(databases, make_splits(dev, final, seed))


def load_dataset(config: dict) -> Dataset:
    options = dict(config)
    kind = options.pop("kind")
    if kind == "bird":
        return load_bird(**options)
    if kind == "toy":
        from .toy import build_toy
        return build_toy(**options)
    raise ValueError(f"unknown dataset kind: {kind}")
