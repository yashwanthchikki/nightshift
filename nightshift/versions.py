"""Version history for an agent's prompts, like git for prompts.

    import nightshift

    cards = nightshift.load("build")
    cards.save("system_prompt", "Better words.", note="shorter", scores={"text": 0.71})
    cards.use("system_prompt", 1)
    cards.rollback("system_prompt")          # back to the one used before it
    cards.rollback("system_prompt", 0)       # back to your original words
    cards.restore(3)                         # the whole agent, as it was after change 3
    cards.release("dist")                    # finished code, with the chosen words in it

Everything is kept in one folder. The agent needs only its `in_use` part.
"""

from __future__ import annotations

import ast
import difflib
import json
import shutil
import struct
import sys
import time
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cards import REFERENCE, CardError, CardStore, _write, text_hash

CARDS_FOLDER = "nightshift_cards"
VERSIONS_FOLDER = "nightshift_versions"


@dataclass(frozen=True)
class Version:
    """One version of one prompt. The words are always there. The vector is optional."""

    name: str
    number: int  # 0 is the original
    text: str
    note: str = ""
    time: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)  # e.g. {"text": 0.71, "vector": 0.78}
    vector: dict[str, Any] | None = None  # {"file", "shape", "model", "hash"}


def default_volume(cards: str | Path) -> Path:
    """Beside the build and not inside it, because packing again replaces the build."""
    return Path(cards).resolve().parent.parent / VERSIONS_FOLDER


def write_vector(path: Path, rows: list[list[float]]) -> None:
    """Save as a standard .safetensors file, without needing PyTorch."""
    data = array("f", (x for row in rows for x in row))
    if sys.byteorder == "big":
        data.byteswap()
    raw = data.tobytes()
    header = json.dumps({"card": {"dtype": "F32", "shape": [len(rows), len(rows[0])],
                                  "data_offsets": [0, len(raw)]}}).encode()
    header += b" " * (-len(header) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(header)) + header + raw)


def read_vector(path: Path) -> list[list[float]]:
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    rows, width = json.loads(raw[8: 8 + size])["card"]["shape"]
    data = array("f", raw[8 + size:])
    if sys.byteorder == "big":
        data.byteswap()
    return [list(data[i * width: (i + 1) * width]) for i in range(rows)]


class Versions(CardStore):
    """A CardStore with history. Nothing is ever deleted, so every step can be undone."""

    def __init__(self, image: str | Path, volume: str | Path | None = None):
        super().__init__(image, volume or default_volume(image))
        self._log = self.volume / "history.jsonl"

    def version(self, name: str, number: int | None = None) -> Version:
        original = self._original(name)
        number = self.active(name) if number is None else number
        if number == 0:
            return Version(name, 0, original.text, "your original words")
        path = self._folder(name) / f"v{number:04d}.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw = self._in_use(name)  # the other versions may not have been copied here
            if raw.get("version") != number:
                raise CardError(f"{name} has no version {number} here") from None
        return Version(name, number, raw["text"], raw.get("note", ""), raw.get("time", 0.0),
                       raw.get("scores", {}), raw.get("vector"))

    def all(self, name: str) -> list[Version]:
        return [self.version(name, n) for n in self.versions(name)]

    def words(self, name: str, number: int | None = None) -> str:
        return self.version(name, number).text

    def vector(self, name: str, number: int | None = None) -> list[list[float]] | None:
        """The trained vectors of a version, or None if it only has words."""
        v = self.version(name, number)
        if v.vector is None:
            return None
        path = self._folder(name) / v.vector["file"]
        if not path.exists():
            path = self.volume / "in_use" / f"{name}.{v.vector['file']}"
        rows = read_vector(path)
        if _rows_hash(rows) != v.vector["hash"]:
            raise CardError(f"the vector file of {name} version {v.number} is damaged")
        return rows

    def save(self, name: str, text: str, note: str = "", scores: dict[str, float] | None = None,
             vector: Any = None, model: str = "") -> int:
        """Keep a new version. It is not used until you say so."""
        folder = self._need_volume(name)
        if not isinstance(text, str) or not text.strip():
            raise CardError("a version needs words, even when it has a vector")
        self._prepare(folder)
        number = max(self.versions(name)[-1], self.active(name)) + 1
        about = None
        if vector is not None:
            if not model:
                raise CardError("say which model the vector was trained for. It fits no other")
            rows = vector.tolist() if hasattr(vector, "tolist") else [list(r) for r in vector]
            if not rows or not rows[0] or len({len(r) for r in rows}) != 1:
                raise CardError("a vector card is a table of numbers with rows of equal length")
            file = f"v{number:04d}.safetensors"
            write_vector(folder / file, rows)
            about = {"file": file, "shape": [len(rows), len(rows[0])], "model": model,
                     "hash": _rows_hash(read_vector(folder / file))}
        with (folder / f"v{number:04d}.json").open("x", encoding="utf-8") as f:
            json.dump({"text": text, "note": note, "time": time.time(), "scores": scores or {},
                       "vector": about}, f, ensure_ascii=False, indent=2)
        return number

    def _prepare(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        ignore = self.volume / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# These hold your users' questions.\nlog/\nfeedback.jsonl\n")

    def _put_in_use(self, name: str, number: int) -> None:
        folder = self.volume / "in_use"
        self._prepare(folder)
        v = self.version(name, number)
        if v.vector:
            target = folder / f"{name}.{v.vector['file']}"
            if not target.exists():
                temp = folder / f".{target.name}"
                shutil.copyfile(self._folder(name) / v.vector["file"], temp)
                temp.replace(target)
        _write(folder / f"{name}.json", json.dumps(
            {"version": v.number, "text": v.text, "note": v.note, "time": v.time, "scores": v.scores,
             "vector": v.vector, "original": text_hash(self._original(name).text)},
            indent=2, ensure_ascii=False))
        for old in folder.glob(f"{name}.v*.safetensors"):
            if not v.vector or old.name != f"{name}.{v.vector['file']}":
                old.unlink()  # only this copy. The version itself stays in `all`

    # Switching. Each switch is one numbered change in the history of the whole agent.

    def history(self) -> list[dict]:
        """Every switch so far, oldest first. Change 0 is the agent you packed."""
        out = [{"change": 0, "time": 0.0, "what": "your original words", "active": {}}]
        if self._log.exists():
            for line in self._log.read_text(encoding="utf-8").splitlines():
                try:
                    out.append({"change": len(out), **json.loads(line)})
                except json.JSONDecodeError:
                    continue  # a line cut short by a crash
        return out

    def _state(self) -> dict[str, list]:
        """The version in use for each prompt, and the original text that it belongs to."""
        return {n: [text_hash(c.text), self.active(n)] for n, c in self.originals.items()}

    def _switch(self, wanted: dict[str, int], what: str) -> None:
        for name, number in wanted.items():  # check everything before changing anything
            self._need_volume(name)
            self.version(name, number)
        changed = {n: v for n, v in wanted.items() if v != self.active(n)}
        if not changed:
            return
        for name, number in changed.items():
            self._put_in_use(name, number)
        text = json.dumps({"time": time.time(), "what": what, "active": self._state()}) + "\n"
        if self._log.exists() and not self._log.read_bytes().endswith(b"\n"):
            text = "\n" + text  # the last line was cut short
        with self._log.open("a", encoding="utf-8") as f:
            f.write(text)

    def use(self, name: str, number: int) -> None:
        self._switch({name: number}, f"{name} to version {number}")

    def rollback(self, name: str, number: int | None = None) -> int:
        """Go back to an earlier version. With no number, to the last one used before this one.

        Doing it again goes further back. It never lands on a version that was saved but not used.
        """
        now = self.active(name)
        if number is None:
            mine = text_hash(self._original(name).text)
            used = {0} | {v for h in self.history() for n, (text, v) in h["active"].items()
                          if n == name and text == mine}
            earlier = [v for v in used if v < now]
            if not earlier:
                raise CardError(f"{name} is already on your original words")
            number = max(earlier)
        elif number >= now:
            raise CardError(f"{name} is on version {now}, so {number} is not a step back. "
                            "To move forward, use `use`")
        self._switch({name: number}, f"{name} back to version {number}")
        return number

    def restore(self, change: int) -> None:
        """Put every prompt back as it was after a change. 0 is the agent you packed."""
        past = self.history()
        if not 0 <= change < len(past):
            raise CardError(f"there is no change {change}. The last one is {past[-1]['change']}")
        then = past[change]["active"]
        rewritten = [n for n, (text, v) in then.items()
                     if v and (n not in self.originals or text_hash(self.originals[n].text) != text)]
        if rewritten:
            raise CardError(f"you have rewritten or removed {', '.join(rewritten)} since change "
                            f"{change}, so the agent cannot go back to it")
        self._switch({n: then.get(n, [None, 0])[1] for n in self.originals},
                     f"whole agent back to change {change}")

    def diff(self, name: str, old: int, new: int) -> str:
        a, b = self.words(name, old), self.words(name, new)
        return "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), f"version {old}",
                                              f"version {new}", lineterm=""))

    def train(self, tests: str | Path, ask: str, upstream: str, **options):
        """Improve one prompt now. It saves a new version, and `use` puts it to work."""
        from .train import Trainer, read_tests
        return Trainer(self, ask, upstream, **options).run(read_tests(tests))

    def release(self, out: str | Path) -> dict[str, int]:
        """Write finished code: the packed agent with the chosen words in place of references.

        The result does not need nightshift. Use it wherever only words work, such as MCP tools.
        """
        build, out = self.image.resolve().parent, Path(out).resolve()
        if out == build or out in build.parents or build in out.parents:
            raise CardError("choose a new folder outside the build")
        if out.exists() and any(out.iterdir()):
            raise CardError(f"{out} is not empty. Choose a new folder")
        words = {n: self.words(n) for n in self.originals}
        changed = {}
        for path in sorted(build.rglob("*.py")):
            raw = path.read_bytes()
            if b"[[nightshift:" in raw:
                changed[path.relative_to(build)] = self._put_back(raw, words)
        shutil.copytree(build, out, dirs_exist_ok=True, symlinks=True,
                        ignore=shutil.ignore_patterns(CARDS_FOLDER, "__pycache__"))
        for inside, data in changed.items():
            (out / inside).write_bytes(data)
        return {n: self.active(n) for n in self.originals}

    def _put_back(self, raw: bytes, words: dict[str, str]) -> bytes:
        from .pack import Found, _pieces, rewrite

        found = []
        for node in ast.walk(ast.parse(raw)):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            if not REFERENCE.search(node.value):
                continue
            # Curly brackets mean something in a template, so new words must have theirs doubled.
            template = any(not fixed for fixed, _ in _pieces(node.value) or [])

            def swap(match) -> str:
                self._swap(match, None)  # refuses a reference that does not belong
                text = words[match[1]]
                return text.replace("{", "{{").replace("}", "}}") if template else text

            found.append(Found(node, REFERENCE.sub(swap, node.value), []))
        return rewrite(raw, found)


def _rows_hash(rows: list[list[float]]) -> str:
    import hashlib
    return hashlib.sha256(array("f", (x for r in rows for x in r)).tobytes()).hexdigest()[:16]


def load(build: str | Path = "build", versions: str | Path | None = None) -> Versions:
    """Open the prompts of a packed agent."""
    return Versions(Path(build) / CARDS_FOLDER, versions)
