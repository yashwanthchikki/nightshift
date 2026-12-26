"""Move the prompts of a finished agent into cards, in a copy of its code.

It looks for fixed text in these places:
    the docstring of a function with a @tool decorator
    a variable or argument whose name says prompt, instructions, persona or system message
    a system message
Text that is put together while the agent runs is left alone and listed.
"""

from __future__ import annotations

import ast
import inspect
import re
import shutil
import string
from dataclasses import dataclass, field
from pathlib import Path

from .cards import REFERENCE, Card, CardStore
from .versions import CARDS_FOLDER

_IGNORED = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
_PROMPT_NAME = re.compile(r"prompt|instruction|persona|system_?message|^system$", re.I)
_SYSTEM_CLASS = re.compile(r"^System(Message|Prompt)\w*$")
_ARGS = re.compile(r"^\s*(Args|Arguments|Parameters|Params|Returns?|Raises|Yields|Examples?)\s*:?\s*$"
                   r"|^\s*:(param|return|raises|type)", re.M)


@dataclass
class Found:
    """One string in the source that will be changed."""

    node: ast.Constant
    new: str
    cards: list[Card]


@dataclass
class Plan:
    files: dict[Path, list[Found]] = field(default_factory=dict)  # paths inside the source folder
    left_alone: list[str] = field(default_factory=list)

    @property
    def cards(self) -> list[Card]:
        return [c for found in self.files.values() for f in found for c in f.cards]


def _is_sentence(text: str) -> bool:
    return len(text.split()) >= 4


def _pieces(text: str) -> list[tuple[bool, str]] | None:
    """Split a template into (is fixed, text) pieces. None if it is not clear what is fixed."""
    if re.search(r"%\(\w+\)[sdrf]|%[sdr]\b", text):
        return None
    try:
        parts = list(string.Formatter().parse(text))
    except ValueError:
        return None if "{{" in text else [(True, text)]
    names = [name for _, name, _, _ in parts if name is not None]
    if names and not all(re.fullmatch(r"[A-Za-z_]\w*([.\[][\w.\[\]]*)?|", n) for n in names):
        return [(True, text)]  # curly brackets that are ordinary text, such as a JSON example
    if "{{" in text or "}}" in text:
        return None  # may or may not be a template
    return [(not re.fullmatch(r"\{[^{}]*\}", p), p) for p in re.split(r"(\{[^{}]*\})", text) if p]


class _Finder(ast.NodeVisitor):
    def __init__(self, path: str, include: set[str], skip: set[str], taken: set[str]):
        self.path, self.include, self.skip, self.taken = path, include, skip, taken
        self.found: list[Found] = []
        self.left_alone: list[str] = []
        self.seen: set[int] = set()

    def _name(self, wanted: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_.\-]", "_", wanted).lower()
        name, i = base, 2
        while name in self.taken:
            name, i = f"{base}_{i}", i + 1
        self.taken.add(name)
        return name

    def _where(self, node: ast.AST) -> str:
        return f"{self.path}:{node.lineno}"

    def _skip(self, node: ast.AST, name: str, why: str) -> None:
        self.left_alone.append(f"{self._where(node)} {name}: {why}")

    def _take(self, node: ast.expr, name: str, sure: bool) -> None:
        """`sure` means the place says that this is a prompt."""
        if id(node) in self.seen:
            return
        self.seen.add(id(node))
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            if sure and isinstance(node, (ast.JoinedStr, ast.BinOp)):
                self._skip(node, name, "put together while the agent runs")
            return
        text = node.value
        if not _is_sentence(text) or REFERENCE.search(text):
            return
        if name in self.skip:
            self._skip(node, name, "skipped, as you asked")
            return
        if not sure and name not in self.include:
            if len(text.split()) >= 12:
                self._skip(node, name, f"may be a prompt. To take it, add --include {name}")
            return
        pieces = _pieces(text)
        if pieces is None:
            self._skip(node, name, "it is not clear which parts are fixed")
            return
        cards, new = [], ""
        for fixed, piece in pieces:
            body = piece.strip()
            if fixed and _is_sentence(body):
                card = Card(self._name(name), body, self._where(node))
                cards.append(card)
                piece = piece.replace(body, card.reference, 1)
            new += piece
        if cards:
            self.found.append(Found(node, new, cards))
        else:
            self._skip(node, name, "too little fixed text")

    # Places to look

    def _function(self, node) -> None:
        def called(d: ast.expr) -> str:
            d = d.func if isinstance(d, ast.Call) else d
            return d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", "")

        tool = any(called(d) in ("tool", "function_tool", "tool_plain") for d in node.decorator_list)
        first = node.body[0] if node.body else None
        if (tool and isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)):
            self.seen.add(id(first.value))
            self._docstring(first.value, node.name)
        self.generic_visit(node)

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def _docstring(self, node: ast.Constant, name: str) -> None:
        """Take the description. Leave the argument list, because frameworks read it."""
        if name in self.skip:
            self._skip(node, name, "skipped, as you asked")
            return
        text = inspect.cleandoc(node.value)
        args = _ARGS.search(text)
        body = (text[: args.start()] if args else text).strip()
        if not body or REFERENCE.search(body):
            return
        # A framework that reads the argument list may also rejoin the paragraphs in its own way,
        # so each paragraph gets its own card and the breaks between them stay in the code.
        parts = re.split(r"(\n\s*\n)", body) if args else [body]
        cards = [Card(self._name(name), p, self._where(node)) for p in parts[::2]]
        parts[::2] = [c.reference for c in cards]
        self.found.append(Found(node, text.replace(body, "".join(parts), 1), cards))

    def _assign(self, target: ast.expr, value: ast.expr | None) -> None:
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
        if name and value is not None:
            self._take(value, name, bool(_PROMPT_NAME.search(name)))

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._assign(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._assign(node.target, node.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if _SYSTEM_CLASS.match(name):
            for value in [*node.args[:1], *(k.value for k in node.keywords if k.arg == "content")]:
                self._take(value, "system_message", True)
        for k in node.keywords:
            if k.arg and _PROMPT_NAME.search(k.arg):
                self._take(k.value, k.arg, True)
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        pairs = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
        role = pairs.get("role")
        if isinstance(role, ast.Constant) and role.value in ("system", "developer") and "content" in pairs:
            self._take(pairs["content"], "system_message", True)
        for k, v in pairs.items():
            if isinstance(k, str) and _PROMPT_NAME.search(k):
                self._take(v, k, True)
        self.generic_visit(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:  # ("system", "You are ...")
        if (len(node.elts) == 2 and isinstance(node.elts[0], ast.Constant)
                and node.elts[0].value in ("system", "developer")):
            self._take(node.elts[1], "system_message", True)
        self.generic_visit(node)


def _python_files(source: Path, out: Path) -> list[Path]:
    return sorted(p for p in source.rglob("*.py")
                  if not _IGNORED & set(p.relative_to(source).parts) and out not in p.parents)


def make_plan(source: Path, out: Path, include: set[str] = frozenset(),
              skip: set[str] = frozenset()) -> Plan:
    plan, taken = Plan(), set()
    for path in _python_files(source, out):
        inside = path.relative_to(source)
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, ValueError) as e:
            plan.left_alone.append(f"{inside}: cannot be read as Python ({e})")
            continue
        finder = _Finder(str(inside), set(include), set(skip), taken)
        finder.visit(tree)
        plan.left_alone += finder.left_alone
        if finder.found:
            plan.files[inside] = finder.found
    unknown = set(include) - {f.split(" ", 1)[1].split(":")[0] for f in plan.left_alone if " " in f} \
        - {re.sub(r"_\d+$", "", c.name) for c in plan.cards}
    lowered = {c.name for c in plan.cards}
    for name in sorted(n for n in unknown if n.lower() not in lowered):
        raise ValueError(f"--include {name}: no fixed text with that name was found")
    return plan


def rewrite(raw: bytes, found: list[Found]) -> bytes:
    """Change only the chosen strings, then prove that nothing else moved."""
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    encoding = _encoding(raw)
    # Python counts columns in UTF-8 bytes, whatever the file itself uses.
    lines = raw[len(bom):].decode(encoding).encode("utf-8").splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    data = b"".join(lines)
    for f in sorted(found, key=lambda f: (f.node.lineno, f.node.col_offset), reverse=True):
        begin = starts[f.node.lineno - 1] + f.node.col_offset
        end = starts[f.node.end_lineno - 1] + f.node.end_col_offset
        data = data[:begin] + repr(f.new).encode("utf-8") + data[end:]
    result = bom + data.decode("utf-8").encode(encoding)

    expected = ast.parse(raw)
    wanted = {(f.node.lineno, f.node.col_offset): f.new for f in found}
    for node in ast.walk(expected):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = wanted.pop((node.lineno, node.col_offset), node.value)
    if wanted or ast.dump(expected) != ast.dump(ast.parse(result)):
        raise RuntimeError("the changed file does not match the original. Nothing was packed")
    return result


def _encoding(raw: bytes) -> str:
    import io
    import tokenize
    return tokenize.detect_encoding(io.BytesIO(raw).readline)[0].replace("utf-8-sig", "utf-8")


def write_build(source: Path, out: Path, plan: Plan) -> None:
    """Copy the agent to `out` with references in place of prompts. The source is only read."""
    source, out = source.resolve(), out.resolve()
    if out == source or out in source.parents:
        raise ValueError("--out must be a new folder, not the agent's own folder")
    if (source / CARDS_FOLDER).exists():
        raise ValueError(f"{source} has already been packed. Pack the original code instead")
    if out.exists() and any(out.iterdir()) and not (out / CARDS_FOLDER).is_dir():
        raise ValueError(f"{out} has other files in it. Choose another folder")
    changed = {inside: rewrite((source / inside).read_bytes(), found)
               for inside, found in plan.files.items()}
    if out.exists():
        shutil.rmtree(out)

    def ignore(folder: str, names: list[str]) -> list[str]:
        return [n for n in names if n in _IGNORED or (Path(folder) / n).resolve() == out]

    shutil.copytree(source, out, ignore=ignore, symlinks=True)
    for inside, data in changed.items():
        (out / inside).write_bytes(data)
    CardStore.create(out / CARDS_FOLDER, plan.cards)
