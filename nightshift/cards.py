"""Cards: the prompts that nightshift is allowed to change.

The image holds the original text of every card and is only read:
    <image>/<name>.json
Improved versions live on a volume, so they survive a new container:
    <volume>/cards/<name>/<hash of the original text>/v0001.json
    <volume>/cards/<name>/<hash of the original text>/active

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
    """Write in one step, so that no reader ever sees half a file."""
    temp = path.with_name(f".{path.name}.{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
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
        return self.volume / "cards" / name / text_hash(self._original(name).text)

    def active(self, name: str) -> int:
        """The version in use. 0 is the original text."""
        folder = self._folder(name)
        try:
            return int((folder / "active").read_text()) if folder else 0
        except (FileNotFoundError, ValueError):
            return 0

    def text(self, name: str) -> str:
        version = self.active(name)
        if version == 0:
            return self._original(name).text
        try:
            path = self._folder(name) / f"v{version:04d}.json"
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        except (OSError, ValueError, KeyError) as e:
            print(f"nightshift: {name} version {version} cannot be read ({e}). "
                  "Using the original text.", file=sys.stderr)
            return self._original(name).text

    def versions(self, name: str) -> list[int]:
        folder = self._folder(name)
        found = folder.glob("v*.json") if folder and folder.is_dir() else []
        return [0, *sorted(int(p.stem[1:]) for p in found)]

    def save(self, name: str, text: str, note: str = "") -> int:
        """Keep a new version. It is not used until it is activated."""
        folder = self._need_volume(name)
        folder.mkdir(parents=True, exist_ok=True)
        version = self.versions(name)[-1] + 1
        with (folder / f"v{version:04d}.json").open("x", encoding="utf-8") as f:
            json.dump({"text": text, "note": note, "time": time.time()}, f, ensure_ascii=False)
        return version

    def activate(self, name: str, version: int) -> None:
        """Switch versions. Going back is the same call with an older number."""
        folder = self._need_volume(name)
        if version not in self.versions(name):
            raise CardError(f"{name} has no version {version}")
        folder.mkdir(parents=True, exist_ok=True)
        _write(folder / "active", str(version))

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
