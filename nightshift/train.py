"""Improve the words of one prompt, when someone asks for it.

Nothing here runs by itself. Starting or restarting the agent never trains and never changes a
version. A new version is saved only at the very end, and it is not used until someone says so.

How it finds the prompt to change:
    1. Ask the agent the test questions and see which it gets wrong.
    2. For each prompt that those questions used, have the model write a few new wordings.
    3. Try each wording on its own, with every other prompt as it was.
    4. Take the one that fixes the most, and check it on questions that it has not seen.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .agent.model import ModelError
from .agent.server import ServerModel
from .cards import CardError, CardStore
from .gateway import Gateway
from .versions import Versions

REWRITE = """You improve one prompt of an AI agent. The agent has several prompts, and this one may or may not be the cause of its mistakes.

The prompt now:
<prompt>
{words}
</prompt>

Questions that the agent got wrong:
{mistakes}

Write a better version of the prompt.
- Give general advice that also helps with other questions. Never mention these questions or their answers.
- Keep every rule and output format that is already there.
- Keep it about the same length.
Reply with the new prompt between <prompt> and </prompt>, and nothing else."""


@dataclass(frozen=True)
class Test:
    question: str
    answer: str


@dataclass
class Asked:
    passed: bool
    got: str
    cards: frozenset[str]
    failed_to_run: str = ""


@dataclass
class Outcome:
    message: str
    name: str = ""
    version: int | None = None  # None means that nothing was saved
    scores: dict[str, float] = field(default_factory=dict)


def read_tests(path: str | Path) -> list[Test]:
    tests = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            test = Test(str(raw["question"]), str(raw["answer"]))
        except (ValueError, KeyError, TypeError):
            raise ValueError(f'{path}, line {i}: write {{"question": "...", "answer": "..."}}') from None
        if not test.question.strip() or not test.answer.strip():
            raise ValueError(f"{path}, line {i}: the question or the answer is empty")
        tests.append(test)
    if len({t.question for t in tests}) != len(tests):
        raise ValueError(f"{path} has the same question twice")
    if len(tests) < 6:
        raise ValueError(f"{path} has {len(tests)} questions. At least 6 are needed, and 30 or more is better")
    return tests


def split_tests(tests: list[Test]) -> tuple[list[Test], list[Test]]:
    """Half to learn from and half to check with. A question is always on the same side,
    unless questions are added or removed."""
    order = sorted(tests, key=lambda t: hashlib.sha256(t.question.encode()).hexdigest())
    return order[::2], order[1::2]


def contains(answer: str, got: str) -> bool:
    """The right answer appears in the reply as whole words. Case and spacing do not matter."""
    def plain(s: str) -> str:
        return " ".join(s.lower().split())
    return re.search(rf"(?<!\w){re.escape(plain(answer))}(?!\w)", plain(got)) is not None


def judge_with(command: str) -> Callable[[Test, str], bool]:
    """Your own check. It reads question, answer and got as JSON. Exit code 0 is right, 1 is wrong."""
    def judge(test: Test, got: str) -> bool:
        done = subprocess.run(shlex.split(command), text=True, capture_output=True, input=json.dumps(
            {"question": test.question, "answer": test.answer, "got": got}))
        if done.returncode not in (0, 1):
            raise ValueError(f"the judge command failed: {done.stderr[-500:]}")
        return done.returncode == 0
    return judge


class _Trial(CardStore):
    """The cards in use, with one of them changed in memory only."""

    def __init__(self, cards: Versions):
        super().__init__(cards.image)
        self.now = {name: cards.words(name) for name in cards.originals}
        self.change: dict[str, str] = {}

    def text(self, name: str) -> str:
        return self.change.get(name, self.now[name])


class Trainer:
    def __init__(self, cards: Versions, ask: str, upstream: str, model: str | None = None,
                 judge: Callable[[Test, str], bool] | None = None, timeout: float = 120.0,
                 tries: int = 3, max_prompts: int = 5, say: Callable[[str], None] = print):
        self.cards, self.ask, self.upstream, self.model = cards, shlex.split(ask), upstream, model
        self.judge = judge or (lambda test, got: contains(test.answer, got))
        self.timeout, self.tries, self.max_prompts, self.say = timeout, tries, max_prompts, say
        self.trial = _Trial(cards)
        self.runs = 0

    def _saw(self, path: str, body: dict) -> None:
        if self.model is None and isinstance(body, dict):
            self.model = body.get("model")  # rewrite with the same model that the agent uses

    def _ask(self, test: Test) -> Asked:
        from .cli import _agent_env

        self.gateway.used = set()
        self.runs += 1
        try:
            done = subprocess.run([*self.ask, test.question], cwd=self.cards.image.resolve().parent,
                                  env=_agent_env(self.gateway.url), capture_output=True, text=True,
                                  timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return Asked(False, "", frozenset(self.gateway.used), f"no answer in {self.timeout:g}s")
        used = frozenset(self.gateway.used)
        if done.returncode:
            return Asked(False, done.stdout, used, done.stderr[-800:] or f"exit code {done.returncode}")
        return Asked(self.judge(test, done.stdout), done.stdout, used)

    def _all(self, tests: list[Test]) -> dict[Test, Asked]:
        return {t: self._ask(t) for t in tests}

    def run(self, tests: list[Test]) -> Outcome:
        self.cards._need_volume(next(iter(self.cards.originals), ""))  # stop early if frozen
        self.gateway = Gateway(self.trial, self.upstream, on_request=self._saw).start()
        try:
            return self._run(tests)
        finally:
            self.gateway.shutdown()
            self.gateway.server_close()

    def _run(self, tests: list[Test]) -> Outcome:
        self.tests = tests
        learn, check = split_tests(tests)
        self.say(f"Asking {len(tests)} questions: {len(learn)} to learn from, {len(check)} to check with.")
        before, check_before = self._all(learn), self._all(check)
        everything = [*before.values(), *check_before.values()]
        if all(a.failed_to_run for a in everything):
            raise ValueError(f"the agent could not answer anything:\n{everything[0].failed_to_run}")
        if not any(a.cards for a in everything):
            raise ValueError("no prompt was used. Does the agent read its model address from OPENAI_BASE_URL?")
        good, check_good = sum(a.passed for a in before.values()), sum(a.passed for a in check_before.values())
        self.say(f"Now: {good}/{len(learn)} right, and {check_good}/{len(check)} in the check.")

        # A mistake that goes away by itself would make any new wording look good.
        wrong = [t for t, a in before.items() if not a.passed and not self._ask(t).passed]
        if not wrong:
            return Outcome("There is no steady mistake to learn from. Nothing was changed.")

        seen = Counter(name for t in wrong for name in before[t].cards)
        best: tuple[int, int, str, str] | None = None
        for name, _ in seen.most_common(self.max_prompts):
            mine = [t for t in wrong if name in before[t].cards]
            for i, words in enumerate(self._rewrites(name, mine, before), 1):
                self.trial.change = {name: words}
                fixed = {t: self._ask(t).passed for t in learn}
                score = sum(fixed.values())
                broke = sum(before[t].passed and not ok for t, ok in fixed.items())
                self.say(f"  {name}, wording {i}: {score}/{len(learn)}"
                         + (f", but {broke} got worse" if broke else ""))
                if score > good and (best is None or (score, -broke) > best[:2]):
                    best = (score, -broke, name, words)
        self.trial.change = {}
        if best is None:
            return Outcome("No new wording did better. Nothing was changed.")

        score, _, name, words = best
        self.trial.change = {name: words}
        after = sum(a.passed for a in self._all(check).values())
        self.trial.change = {}
        self.say(f"Best: {name}. In the check it gets {after}/{len(check)}, and it was {check_good}.")
        if after < check_good:
            return Outcome(f"The new wording of {name} did worse on questions it had not seen. "
                           "Nothing was changed.", name)
        scores = {"learn": round(score / len(learn), 4), "check": round(after / len(check), 4)}
        note = (f"trained: learn {good} to {score} of {len(learn)}, check {check_good} to {after} of {len(check)}")
        number = self.cards.save(name, words, note, scores)
        return Outcome(f"Saved {name} version {number}. It is not in use yet.", name, number, scores)

    def _rewrites(self, name: str, mistakes: list[Test], before: dict[Test, Asked]) -> list[str]:
        now = self.trial.now[name]
        listed = "\n\n".join(
            f"Question: {t.question[:500]}\nRight answer: {t.answer[:300]}\n"
            f"The agent said: {(before[t].got.strip() or before[t].failed_to_run)[-500:]}" for t in mistakes[:6])
        if not self.model:
            raise ValueError("say which model writes the new wording, with --model")
        writer = ServerModel(self.model, self.upstream, timeout=600,
                             api_key_env="OPENAI_API_KEY" if os.environ.get("OPENAI_API_KEY") else None)
        # Room for the reply: about twice the prompt, at three characters a token.
        room = max(400, 2 * len(now) // 3)
        try:
            replies = writer.sample(REWRITE.format(words=now, mistakes=listed), room, self.tries)
        except ModelError as e:
            self.say(f"  {name}: the model could not write a new wording ({e})")
            return []
        out: list[str] = []
        for reply in replies:
            found = re.search(r"<prompt>\s*(.*?)\s*</prompt>", re.sub(r"<think>.*?</think>", "", reply, flags=re.S), re.S)
            words = found[1] if found else ""
            if words and words != now and words not in out and self._acceptable(words, now, mistakes, self.tests):
                out.append(words)
        if not out:
            self.say(f"  {name}: no usable new wording")
        return out

    @staticmethod
    def _acceptable(words: str, now: str, mistakes: list[Test], tests: list[Test]) -> bool:
        if "[[nightshift:" in words or len(words) > 2 * len(now) + 400:
            return False
        # Copying a test into the prompt would pass that test and teach nothing.
        def new(text: str) -> bool:
            return contains(text, words) and not contains(text, now)

        return not (any(new(t.question) for t in tests)
                    or any(len(t.answer) >= 4 and new(t.answer) for t in mistakes))
