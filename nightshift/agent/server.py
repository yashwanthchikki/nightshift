"""Any local model behind an OpenAI-style server: vLLM, llama.cpp, Ollama, LM Studio and others.

Uses only the standard library, so the agent's machine needs no GPU and no PyTorch.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

from .model import ModelError, Scored, Written, cut_middle

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class ServerModel:
    """
    base_url      e.g. http://localhost:8000/v1. If left out, OPENAI_BASE_URL is used
    name          the model's name on that server
    api_key_env   name of the environment variable that holds the key, if one is needed.
                  The key itself never goes in the config, because the config is saved in the log.
    extra         extra request fields, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
    """

    def __init__(self, name: str, base_url: str | None = None, api_key_env: str | None = None,
                 timeout: float = 300.0, retries: int = 3, extra: dict[str, Any] | None = None):
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            raise ValueError("give the model a base_url, or set OPENAI_BASE_URL")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.name = name
        self.timeout = timeout
        self.retries = retries
        self.extra = extra or {}
        self.key = os.environ[api_key_env] if api_key_env else None
        self.has_logprobs = True  # until the server shows otherwise

    def labels(self, n: int) -> list[str]:
        every = [*_LETTERS, *(a + b for a in _LETTERS for b in _LETTERS)]
        if n > len(every):
            raise ValueError(f"{n} options, but there are only {len(every)} labels")
        return every[:n]

    def shorten(self, text: str, limit: int) -> str:
        """An estimate, because the tokenizer is on the server. It assumes three bytes a token."""
        if len(text.encode()) <= 3 * limit:
            return text
        for keep in range(min(len(text), 3 * limit), 0, -1):
            short = " ... ".join(h.strip() for h in cut_middle(text, keep))
            if len(short.encode()) <= 3 * limit:
                return short
        return ""

    def count(self, text: str) -> int:
        return -(-len(text.encode()) // 3)

    def size(self, prompt: str) -> None:
        return None  # the server arranges its own input

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                    return json.load(reply)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (400, 413, 422):  # usually a prompt that is too long
                    raise ModelError(f"server refused the request ({e.code}): {detail}") from e
                if e.code < 500 and e.code != 429:  # wrong key, address or model name
                    raise ConnectionError(f"{self.url} answered {e.code}: {detail}") from e
                problem = f"{e.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                problem = str(e)
            if attempt < self.retries:
                time.sleep(2 ** attempt)
        # Stop the whole run. Otherwise a dead server would look like a night of wrong answers.
        raise ConnectionError(f"no answer from {self.url}: {problem}")

    def _chat(self, prompt: str, max_tokens: int, **more) -> tuple[dict, dict]:
        reply = self._post({"model": self.name, "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0, "max_tokens": max_tokens, **more, **self.extra})
        return reply["choices"][0], reply.get("usage") or {}

    def score(self, prompt: str, labels: Sequence[str], length: int | None = None) -> Scored:
        """Score each label from the server's list of likely first tokens.

        Servers return only the top few (20 here), so labels outside it share one low score.
        With no list at all, the label the model wrote gets 1 and the rest get 0.
        """
        if self.has_logprobs:
            try:
                choice, usage = self._chat(prompt, 8, logprobs=True, top_logprobs=20)
            except ModelError:
                choice, usage = self._chat(prompt, 8)  # raises again if the prompt was the problem
                self.has_logprobs = False
        else:
            choice, usage = self._chat(prompt, 8)
        tokens = (choice.get("logprobs") or {}).get("content") or []
        text = _without_thinking(choice["message"].get("content") or "")
        wrote = re.match(r"[\W_]*([A-Z]{1,2})(?![A-Za-z])", text)
        written = wrote.group(1) if wrote and wrote.group(1) in labels else None

        found: dict[str, float] = {}
        # If the reply "AB" came as "A" then "B", the first token's scores are not label scores.
        if tokens and (written is None or tokens[0]["token"].strip() == written):
            for item in tokens[0].get("top_logprobs") or []:
                label = item["token"].strip()
                if label in labels:
                    found[label] = max(found.get(label, float("-inf")), item["logprob"])
        if found:
            low = min(found.values()) - 1.0
            scores = [found.get(x, low) for x in labels]
        elif written:
            scores = [float(x == written) for x in labels]
        else:
            raise ModelError(f"the reply was not a label: {text[:80]!r}. "
                             "If this is a thinking model, turn thinking off with `extra`.")
        return Scored(scores, usage.get("prompt_tokens", 0))

    def write(self, prompt: str, max_new_tokens: int, length: int | None = None) -> Written:
        choice, usage = self._chat(prompt, max_new_tokens)
        return Written(choice["message"].get("content") or "", usage.get("prompt_tokens", 0),
                       usage.get("completion_tokens", 0))

    def sample(self, prompt: str, max_new_tokens: int, n: int) -> list[str]:
        return [self._chat(prompt, max_new_tokens, temperature=0.8, top_p=0.95, seed=i)[0]
                ["message"].get("content") or "" for i in range(n)]


def _without_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
