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


class Model(Protocol):
    def labels(self, n: int) -> list[str]:
        """Return n short labels that this model can score in one step."""

    def score(self, prompt: str, labels: Sequence[str]) -> Scored: ...

    def write(self, prompt: str, max_new_tokens: int) -> Written: ...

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

    def score(self, prompt: str, labels: Sequence[str]) -> Scored:
        asked = self._words(self._question(prompt))
        scores = []
        for label in labels:
            line = re.search(rf"^{re.escape(label)}: (.*)$", prompt, re.M)
            words = self._words(line.group(1)) if line else set()
            scores.append(len(asked & words) / (1 + 0.1 * len(words)))
        return Scored(scores, len(prompt.split()))

    def write(self, prompt: str, max_new_tokens: int) -> Written:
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

    @contextmanager
    def _guard(self):
        try:
            with self.torch.inference_mode():
                yield
        except self.torch.OutOfMemoryError as e:
            self.torch.cuda.empty_cache()
            raise ModelError("out of GPU memory") from e

    def score(self, prompt: str, labels: Sequence[str]) -> Scored:
        ids = self._encode(prompt)
        with self._guard():
            logits = self.model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        logp = self.torch.log_softmax(logits, dim=-1)
        return Scored([logp[self._label_ids[x]].item() for x in labels], ids.shape[1])

    def write(self, prompt: str, max_new_tokens: int) -> Written:
        ids = self._encode(prompt)
        pad = self.tokenizer.pad_token_id
        with self._guard():
            out = self.model.generate(
                input_ids=ids, attention_mask=self.torch.ones_like(ids),
                max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                top_p=None, top_k=None,
                pad_token_id=pad if pad is not None else self.tokenizer.eos_token_id)
        new = out[0, ids.shape[1]:]
        return Written(self.tokenizer.decode(new, skip_special_tokens=True),
                       ids.shape[1], len(new))

    def sample(self, prompt: str, max_new_tokens: int, n: int) -> list[str]:
        ids = self._encode(prompt)
        pad = self.tokenizer.pad_token_id
        texts = []
        for seed in range(n):  # one at a time, to stay inside a small GPU
            self.torch.manual_seed(seed)
            with self._guard():
                out = self.model.generate(
                    input_ids=ids, attention_mask=self.torch.ones_like(ids),
                    max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8, top_p=0.95,
                    pad_token_id=pad if pad is not None else self.tokenizer.eos_token_id)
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
