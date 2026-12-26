"""Models the agent can use.

A model does two things: score a fixed list of options, or write text.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol, Sequence


class ModelError(Exception):
    """The model could not answer this one question. The rest of the run can go on."""


@dataclass
class Scored:
    scores: list[float]
    prompt_tokens: int


@dataclass
class Written:
    text: str
    prompt_tokens: int
    output_tokens: int


def cut_middle(items: Sequence, limit: int) -> tuple[Sequence, Sequence]:
    """Keep the start and the end, because either one may hold what is being asked."""
    tail = limit // 2
    return items[: limit - tail], items[len(items) - tail:]


class Model(Protocol):
    def labels(self, n: int) -> list[str]:
        """Return n short labels that this model can score in one step."""

    # `length` pads the input to exactly that many tokens. The padding is hidden from the model,
    # so the answer stays the same. Models that cannot do this ignore it.

    def score(self, prompt: str, labels: Sequence[str], length: int | None = None) -> Scored: ...

    def write(self, prompt: str, max_new_tokens: int, length: int | None = None) -> Written: ...

    def shorten(self, text: str, limit: int) -> str:
        """Cut text to at most `limit` tokens. Text that fits comes back unchanged."""

    def count(self, text: str) -> int:
        """How many tokens a piece of text takes."""

    def size(self, prompt: str) -> int | None:
        """How many tokens a prompt takes, or None if this model cannot pad its input."""

    def sample(self, prompt: str, max_new_tokens: int, n: int) -> list[str]:
        """Write n different attempts. Replay uses these to test a node that writes text."""


class ToyModel:
    """A fake model made of word matching. It lets the whole loop run with no GPU.

    It makes real mistakes on lookalike tables, which is what the later stages need.
    """

    def labels(self, n: int) -> list[str]:
        return [f"T{i}" for i in range(n)]

    @staticmethod
    def _words(text: str) -> set[str]:
        return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower())}

    @staticmethod
    def _question(prompt: str) -> str:
        return prompt.rsplit("Question:", 1)[1].split("\n", 1)[0]

    def shorten(self, text: str, limit: int) -> str:
        words = text.split()
        if len(words) <= limit:
            return text
        head, tail = cut_middle(words, limit - 1)
        return " ".join([*head, "...", *tail])

    def count(self, text: str) -> int:
        return len(text.split())

    def size(self, prompt: str) -> None:
        return None

    def score(self, prompt: str, labels: Sequence[str], length: int | None = None) -> Scored:
        asked = self._words(self._question(prompt))
        scores = []
        for label in labels:
            line = re.search(rf"^{re.escape(label)}: (.*)$", prompt, re.M)
            words = self._words(line.group(1)) if line else set()
            scores.append(len(asked & words) / (1 + 0.1 * len(words)))
        return Scored(scores, len(prompt.split()))

    def write(self, prompt: str, max_new_tokens: int, length: int | None = None) -> Written:
        question = self._question(prompt)
        table = re.search(r'CREATE TABLE "?(\w+)"?', prompt)
        if table is None:  # the planner prompt shows no tables
            text = "1. Find the rows.\n2. Work out the answer."
        else:
            total = re.search(r"total (\w+)", question, re.I)
            what = f"SUM({total.group(1)})" if total else "COUNT(*)"
            text = f"SELECT {what} FROM {table.group(1)}"
            where = re.search(r"in (\w+)\?", question)
            if where:
                text += f" WHERE city = '{where.group(1)}'"
        return Written(text, len(prompt.split()), len(text.split()))

    def sample(self, prompt: str, max_new_tokens: int, n: int) -> list[str]:
        first = self.write(prompt, max_new_tokens).text
        other = [first.split(" WHERE")[0], first.replace("COUNT(*)", "COUNT(*) + 1")]
        return [first, *other][:n]


class HFModel:
    """A local Hugging Face model. Always picks the most likely token, so runs repeat."""

    def __init__(self, name: str, dtype: str = "float16", device: str | None = None,
                 max_prompt_tokens: int = 12000):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_prompt_tokens = max_prompt_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
        self.model.to(self.device).eval().requires_grad_(False)
        self._label_ids = self._find_labels()

    def _find_labels(self) -> dict[str, int]:
        """Find A, B, ... AA, AB, ... that this tokenizer stores as a single token."""
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        found = {}
        for label in [*letters, *(a + b for a in letters for b in letters)]:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) == 1 and ids[0] != self.tokenizer.unk_token_id:
                found[label] = ids[0]
        return found

    def labels(self, n: int) -> list[str]:
        if n > len(self._label_ids):
            raise ValueError(f"{n} options, but this tokenizer has only "
                             f"{len(self._label_ids)} single-token labels")
        return list(self._label_ids)[:n]

    def _encode(self, prompt: str):
        if self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            ids = self.tokenizer.encode(prompt)
        if len(ids) > self.max_prompt_tokens:
            raise ModelError(f"prompt has {len(ids)} tokens, limit is {self.max_prompt_tokens}")
        return self.torch.tensor([ids], device=self.device)

    def _pad_id(self) -> int:
        pad = self.tokenizer.pad_token_id
        return pad if pad is not None else self.tokenizer.eos_token_id

    def _pad(self, ids, length: int | None):
        """Pad on the left, so that the last token is always the last word of the prompt."""
        real = ids.shape[1]
        length = length or real
        if real > length:
            raise ModelError(f"prompt has {real} tokens, but this node is fixed at {length}")
        padded = self.torch.full((1, length), self._pad_id(), device=self.device)
        padded[:, length - real:] = ids
        mask = self.torch.zeros_like(padded)
        mask[:, length - real:] = 1
        return padded, mask

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def size(self, prompt: str) -> int:
        return self._encode(prompt).shape[1]

    def shorten(self, text: str, limit: int) -> str:
        def ids(t: str) -> list[int]:
            return self.tokenizer.encode(t, add_special_tokens=False)

        whole = ids(text)
        if len(whole) <= limit:
            return text
        # Joining the two halves can add a token or two, so check and tighten.
        for keep in range(limit - len(ids(" ... ")), 0, -1):
            halves = [self.tokenizer.decode(h).replace("\ufffd", "").strip() if h else ""
                      for h in cut_middle(whole, keep)]
            short = " ... ".join(halves).strip()
            if len(ids(short)) <= limit:
                return short
        return ""

    @contextmanager
    def _guard(self):
        try:
            with self.torch.inference_mode():
                yield
        except self.torch.OutOfMemoryError as e:
            self.torch.cuda.empty_cache()
            raise ModelError("out of GPU memory") from e

    def score(self, prompt: str, labels: Sequence[str], length: int | None = None) -> Scored:
        ids = self._encode(prompt)
        padded, mask = self._pad(ids, length)
        with self._guard():
            logits = self.model(input_ids=padded, attention_mask=mask, logits_to_keep=1,
                                position_ids=(mask.cumsum(-1) - 1).clamp(min=0)).logits[0, -1].float()
        logp = self.torch.log_softmax(logits, dim=-1)
        return Scored([logp[self._label_ids[x]].item() for x in labels], ids.shape[1])

    def write(self, prompt: str, max_new_tokens: int, length: int | None = None) -> Written:
        ids = self._encode(prompt)
        padded, mask = self._pad(ids, length)
        with self._guard():
            out = self.model.generate(
                input_ids=padded, attention_mask=mask,
                max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                top_p=None, top_k=None, pad_token_id=self._pad_id())
        new = out[0, padded.shape[1]:]
        return Written(self.tokenizer.decode(new, skip_special_tokens=True),
                       ids.shape[1], len(new))

    def sample(self, prompt: str, max_new_tokens: int, n: int) -> list[str]:
        ids = self._encode(prompt)
        texts = []
        for seed in range(n):  # one at a time, to stay inside a small GPU
            self.torch.manual_seed(seed)
            with self._guard():
                out = self.model.generate(
                    input_ids=ids, attention_mask=self.torch.ones_like(ids),
                    max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8, top_p=0.95,
                    pad_token_id=self._pad_id())
            texts.append(self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
        return texts


def load_model(config: dict) -> Model:
    options = dict(config)
    kind = options.pop("kind")
    if kind == "toy":
        return ToyModel()
    if kind == "hf":
        return HFModel(**options)
    if kind == "server":
        from .server import ServerModel
        return ServerModel(**options)
    raise ValueError(f"unknown model kind: {kind}")
