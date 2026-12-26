"""Cards: the prompts that nightshift is allowed to change.

The image holds the original text of every card and is only read:
    <image>/<name>.json
Everything else is in one folder, called the volume here:
    <volume>/in_use/<name>.json      the version in use, complete. The agent needs only this
    <volume>/all/<name>/<hash of the original text>/v0001.json      every version ever saved

So git or Docker can ignore everything except in_use. A version changes only when someone asks for
it. Starting, stopping or losing power never does.

Because the folder is named after the original text, a rewritten prompt starts fresh and its old
lessons are set aside without being deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NAME = r"[A-Za-z0-9_.\-]+"
REFERENCE = re.compile(rf"\[\[nightshift:({NAME}):([0-9a-f]{{8}})\]\]")


class CardError(Exception):
    pass


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class Card:
    name: str
    text: str
    where: str = ""  # file and line it came from

    @property
    def reference(self) -> str:
        return f"[[nightshift:{self.name}:{text_hash(self.text)}]]"


def _write(path: Path, text: str) -> None:
    """Write in one step, so that a reader, or a power cut, finds the old file or the new one."""
    temp = path.with_name(f".{path.name}.{os.getpid()}")
    with temp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class CardStore:
    def __init__(self, image: str | Path, volume: str | Path | None = None):
        self.image = Path(image)
        self.volume = Path(volume) if volume else None
        if not self.image.is_dir():
            raise CardError(f"no cards folder at {self.image}")
        self.originals = {}
        for path in sorted(self.image.glob("*.json")):
            card = Card(**json.loads(path.read_text(encoding="utf-8")))
            self.originals[card.name] = card

    @staticmethod
    def create(folder: Path, cards: list[Card]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for c in cards:
            _write(folder / f"{c.name}.json", json.dumps(
                {"name": c.name, "text": c.text, "where": c.where}, indent=2, ensure_ascii=False))

    def _original(self, name: str) -> Card:
        if name not in self.originals:
            raise CardError(f"there is no card called {name!r}")
        return self.originals[name]

    def _folder(self, name: str) -> Path | None:
        if self.volume is None:
            return None
        return self.volume / "all" / name / text_hash(self._original(name).text)

    def _in_use(self, name: str) -> dict:
        """The version in use. Empty means the original text."""
        original = self._original(name)
        if self.volume is None:
            return {}
        path = self.volume / "in_use" / f"{name}.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw["original"] != text_hash(original.text):
                return {}  # the prompt has been rewritten since
            if not isinstance(raw["text"], str) or not isinstance(raw["version"], int):
                raise ValueError("wrong contents")
            return raw
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"nightshift: {path} cannot be read ({e!r}). Using the original text.", file=sys.stderr)
            return {}

    def active(self, name: str) -> int:
        """The version in use. 0 is the original text."""
        return self._in_use(name).get("version", 0)

    def text(self, name: str) -> str:
        return self._in_use(name).get("text", self._original(name).text)

    def versions(self, name: str) -> list[int]:
        folder = self._folder(name)
        found = folder.glob("v*.json") if folder and folder.is_dir() else []
        return [0, *sorted(int(p.stem[1:]) for p in found)]

    def _need_volume(self, name: str) -> Path:
        if os.environ.get("NIGHTSHIFT_FROZEN"):
            raise CardError("cards are frozen (NIGHTSHIFT_FROZEN is set)")
        folder = self._folder(name)
        if folder is None:
            raise CardError("cards can only change when there is a volume to keep them on")
        return folder

    def fill(self, value: Any, used: set[str] | None = None) -> Any:
        """Swap every reference inside a request for its card."""
        if isinstance(value, str):
            return REFERENCE.sub(lambda m: self._swap(m, used), value) if "[[" in value else value
        if isinstance(value, list):
            return [self.fill(v, used) for v in value]
        if isinstance(value, dict):
            return {k: self.fill(v, used) for k, v in value.items()}
        return value

    def _swap(self, match: re.Match, used: set[str] | None) -> str:
        name, wanted = match.groups()
        if text_hash(self._original(name).text) != wanted:
            raise CardError(f"the agent and the cards folder do not match for {name!r}. Pack again.")
        if used is not None:
            used.add(name)
        return self.text(name)
