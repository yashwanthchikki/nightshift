"""The fixed workflow: router, then table picker, then (sometimes) planner, then SQL writer."""

from __future__ import annotations

import re
import time
from typing import Any, Mapping

from ..bench.schema import Table
from . import prompts
from .log import Decision, Run
from .model import Model, ModelError

_SLACK = 16  # spare tokens in a fixed length
_STEP = 512  # the SQL writer's length is a multiple of this
_HINT_MIN = 8  # tokens always kept for the hint

NODES = ("router", "table_picker", "planner", "sql_writer")


def clean_sql(text: str) -> str:
    """Take the query out of a model reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)(?:```|$)", text, re.S | re.I)
    if fenced:
        text = fenced.group(1)
    # "with" is also an ordinary word, so only accept it as the start of WITH x AS (...
    start = re.search(r'\bSELECT\b|\bWITH\s+(RECURSIVE\s+)?["`\w]+\s*(\([^)]*\)\s*)?AS\s*\(', text, re.I)
    return text[start.start():].strip().rstrip(";").strip() if start else text.strip()


class Agent:
    def __init__(self, model: Model, tables: list[Table], max_tables: int = 4,
                 max_columns: int = 12, max_new_tokens: int = 400,
                 question_tokens: int | None = None, too_long: str = "cut"):
        """
        question_tokens   room for the question and its hint together. Setting it gives every
                          node a fixed input length: its own prompt plus this much room.
        too_long          "cut" removes the middle of a longer question and marks the run.
                          "refuse" does not answer it.
        """
        if too_long not in ("cut", "refuse"):
            raise ValueError('too_long must be "cut" or "refuse"')
        if question_tokens is not None and question_tokens < 16:
            raise ValueError("question_tokens must be at least 16")
        self.model = model
        self.tables = {t.key: t for t in tables}
        self.max_tables = max_tables
        self.max_new_tokens = max_new_tokens
        self.table_lines = {t.key: t.summary(max_columns) for t in tables}
        self.question_tokens = question_tokens
        self.too_long = too_long
        self.lengths = self._fixed_lengths()

    def _fixed_lengths(self) -> dict[str, int]:
        """Work out each node's length once: its prompt with no question, plus the room for one."""
        if self.question_tokens is None:
            return {}
        empty = {"question": "", "evidence": ""}
        blank = {
            "router": self._prompt(prompts.ROUTER, prompts.ROUTER_OPTIONS, empty),
            "table_picker": self._prompt(prompts.TABLE_PICKER, self.table_lines, empty),
            "planner": prompts.PLANNER.format(**empty)}
        sizes = {node: self.model.size(text) for node, text in blank.items()}
        # Words can split a little differently once they are joined, so leave some slack.
        return {node: size + self.question_tokens + _SLACK
                for node, size in sizes.items() if size is not None}

    def _length(self, node: str, prompt: str) -> int | None:
        if node in self.lengths:
            return self.lengths[node]
        if not self.lengths:
            return None
        # The SQL writer's tables differ each time, so it uses a few fixed steps, not one length.
        return -(-self.model.size(prompt) // _STEP) * _STEP

    def _fit(self, run: Run, fields: dict) -> dict:
        """Make the question and the hint fit their room. The question goes first."""
        if self.question_tokens is None:
            return fields
        question = self.model.shorten(fields["question"], self.question_tokens - _HINT_MIN)
        if question == fields["question"]:
            room = self.question_tokens - self.model.count(question)
        else:
            room = _HINT_MIN
        evidence = self.model.shorten(fields["evidence"], room)
        run.cut = (question, evidence) != (fields["question"], fields["evidence"])
        if run.cut and self.too_long == "refuse":
            raise ModelError(f"the question is longer than {self.question_tokens} tokens")
        return {"question": question, "evidence": evidence}

    def run(self, question: str, evidence: str = "", question_id: str = "",
            force: Mapping[str, Any] | None = None, session: str = "") -> Run:
        """Answer one question.

        `force` fixes the output of chosen nodes, for example
        {"table_picker": ["shop.orders"]}. Every later node runs again as normal.
        This is the hook that replay uses.
        """
        force = dict(force or {})
        unknown = set(force) - set(NODES)
        if unknown:
            raise ValueError(f"unknown nodes: {sorted(unknown)}")
        run = Run(question_id=question_id, question=question, evidence=evidence, session=session)
        fields = {"question": " ".join(question.split()),
                  "evidence": " ".join(evidence.split()) or "none"}

        try:
            self._answer(run, self._fit(run, fields), force)
        except ModelError as e:
            run.error = str(e)
        return run

    def rerun(self, run: Run, force: Mapping[str, Any]) -> Run:
        """Answer the same question again with some decisions fixed."""
        return self.run(run.question, run.evidence, run.question_id, force, run.session)

    def alternatives(self, run: Run, node: str, limit: int = 5) -> list[Any]:
        """Other decisions this node could have made, most likely first."""
        made = run.decision(node)
        if made.kind == "text":
            limit_tokens = 200 if node == "planner" else self.max_new_tokens
            tried = self.model.sample(made.prompt, limit_tokens, limit)
            same = {clean_sql(made.output) if node == "sql_writer" else made.output.strip()}
            fresh = []
            for text in tried:
                key = clean_sql(text) if node == "sql_writer" else text.strip()
                if key not in same:
                    same.add(key)
                    fresh.append(text)
            return fresh
        order = [o for _, o in sorted(zip(made.scores, made.options), key=lambda x: -x[0])]
        if node != "table_picker":
            return [o for o in order if o != made.output][:limit]
        choices = []
        for lead in order:
            db_id = self.tables[lead].db_id
            rest = [t for t in order if t != lead and self.tables[t].db_id == db_id]
            choice = [lead, *rest][: self.max_tables]
            if choice != made.output:
                choices.append(choice)
        return choices[:limit]

    def _answer(self, run: Run, fields: dict, force: dict) -> None:
        route = self._route(run, fields, force)
        picked = self._pick_tables(run, fields, force)
        steps = ""
        if route == "decompose":
            steps = "Steps:\n" + self._write(run, "planner", prompts.PLANNER.format(**fields),
                                             200, force).strip()
        schema = "\n\n".join(self.tables[key].ddl for key in picked)
        prompt = prompts.SQL_WRITER.format(schema=schema, steps=steps, **fields)
        run.db_id = self.tables[picked[0]].db_id
        run.sql = clean_sql(self._write(run, "sql_writer", prompt, self.max_new_tokens, force))

    def _prompt(self, template: str, lines: Mapping[str, str], fields: dict) -> str:
        labels = self.model.labels(len(lines))
        listed = "\n".join(f"{x}: {line}" for x, line in zip(labels, lines.values()))
        return template.format(options=listed, **fields)

    def _choose(self, run: Run, node: str, template: str, lines: Mapping[str, str],
                fields: dict, force: dict, pick) -> Any:
        options = list(lines)
        if node in force:
            output = force[node]
            for item in output if isinstance(output, list) else [output]:
                if item not in lines:
                    raise ValueError(f"{node} cannot choose {item!r}")
            run.decisions.append(Decision(node, "choice", output, options, forced=True))
            return output
        start = time.perf_counter()
        prompt = self._prompt(template, lines, fields)
        length = self._length(node, prompt)
        scored = self.model.score(prompt, self.model.labels(len(lines)), length)
        output = pick(options, scored.scores)
        run.decisions.append(Decision(
            node, "choice", output, options, scored.scores, prompt=prompt,
            prompt_tokens=scored.prompt_tokens, length=length or 0,
            seconds=time.perf_counter() - start))
        return output

    def _route(self, run: Run, fields: dict, force: dict) -> str:
        return self._choose(run, "router", prompts.ROUTER, prompts.ROUTER_OPTIONS, fields, force,
                            lambda options, scores: options[scores.index(max(scores))])

    def _pick_tables(self, run: Run, fields: dict, force: dict) -> list[str]:
        """Best table first, then the next best from the same database."""

        def pick(options: list[str], scores: list[float]) -> list[str]:
            order = sorted(range(len(options)), key=lambda i: (-scores[i], i))
            db_id = self.tables[options[order[0]]].db_id
            same = [options[i] for i in order if self.tables[options[i]].db_id == db_id]
            return same[: self.max_tables]

        picked = self._choose(run, "table_picker", prompts.TABLE_PICKER, self.table_lines,
                              fields, force, pick)
        if not picked or len({self.tables[key].db_id for key in picked}) != 1:
            raise ValueError("table_picker must choose at least one table, all from one database")
        return picked

    def _write(self, run: Run, node: str, prompt: str, limit: int, force: dict) -> str:
        if node in force:
            run.decisions.append(Decision(node, "text", force[node], forced=True, prompt=prompt))
            return force[node]
        start = time.perf_counter()
        length = self._length(node, prompt)
        written = self.model.write(prompt, limit, length)
        run.decisions.append(Decision(
            node, "text", written.text, prompt=prompt, prompt_tokens=written.prompt_tokens,
            output_tokens=written.output_tokens, length=length or 0,
            seconds=time.perf_counter() - start))
        return written.text
