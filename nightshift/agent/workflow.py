"""The fixed workflow: router, then table picker, then (sometimes) planner, then SQL writer."""

from __future__ import annotations

import re
import time
from typing import Any, Mapping

from ..bench.schema import Table
from . import prompts
from .log import Decision, Run
from .model import Model, ModelError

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
                 max_columns: int = 12, max_new_tokens: int = 400):
        self.model = model
        self.tables = {t.key: t for t in tables}
        self.max_tables = max_tables
        self.max_new_tokens = max_new_tokens
        self.table_lines = {t.key: t.summary(max_columns) for t in tables}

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
            self._answer(run, fields, force)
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

    def _score(self, template: str, lines: Mapping[str, str], fields: dict):
        labels = self.model.labels(len(lines))
        listed = "\n".join(f"{x}: {line}" for x, line in zip(labels, lines.values()))
        prompt = template.format(options=listed, **fields)
        return prompt, self.model.score(prompt, labels)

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
        prompt, scored = self._score(template, lines, fields)
        output = pick(options, scored.scores)
        run.decisions.append(Decision(
            node, "choice", output, options, scored.scores, prompt=prompt,
            prompt_tokens=scored.prompt_tokens, seconds=time.perf_counter() - start))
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
        written = self.model.write(prompt, limit)
        run.decisions.append(Decision(
            node, "text", written.text, prompt=prompt, prompt_tokens=written.prompt_tokens,
            output_tokens=written.output_tokens, seconds=time.perf_counter() - start))
        return written.text
