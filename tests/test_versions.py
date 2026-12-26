import ast
import json
import shutil
from pathlib import Path

import pytest

import nightshift
from nightshift.cards import CardError
from nightshift.cli import main
from nightshift.pack import make_plan, write_build

CODE = '''from tools import tool

SYSTEM_PROMPT = "You are a careful helper."
ANSWER_PROMPT = "Answer the question well.\\n{q}\\nReply with one word only."


@tool
def find(x):
    """Find a thing by name."""
'''


@pytest.fixture
def cards(tmp_path):
    source = tmp_path / "agent"
    source.mkdir()
    (source / "a.py").write_text(CODE)
    write_build(source, tmp_path / "build", make_plan(source, tmp_path / "build"))
    return nightshift.load(tmp_path / "build")


def test_ten_versions_and_back_to_the_sixth(cards):
    for i in range(1, 11):
        cards.use("system_prompt", cards.save("system_prompt", f"Words {i}.", scores={"text": i / 10}))
    assert cards.words("system_prompt") == "Words 10."
    cards.rollback("system_prompt", 6)
    assert cards.active("system_prompt") == 6 and cards.words("system_prompt") == "Words 6."
    assert cards.fill(cards.originals["system_prompt"].reference) == "Words 6."  # what the model gets
    assert len(cards.all("system_prompt")) == 11  # nothing is lost
    cards.use("system_prompt", 10)
    assert cards.save("system_prompt", "Words 11.") == 11


def test_rollback_without_a_number_skips_versions_that_were_never_used(cards):
    cards.use("find", cards.save("find", "one"))
    cards.save("find", "two, never used")
    cards.use("find", cards.save("find", "three"))
    assert [cards.rollback("find"), cards.rollback("find")] == [1, 0]
    with pytest.raises(CardError):
        cards.rollback("find")
    with pytest.raises(CardError):
        cards.rollback("find", 3)  # that is forward


def test_restore_the_whole_agent(cards):
    cards.use("find", cards.save("find", "f1"))                    # change 1
    cards.use("system_prompt", cards.save("system_prompt", "s1"))  # change 2
    cards.use("find", cards.save("find", "f2"))                    # change 3
    cards.use("find", 2)                                           # already there, not a change
    cards.restore(2)
    assert (cards.words("find"), cards.words("system_prompt")) == ("f1", "s1")
    cards.restore(0)
    assert (cards.active("find"), cards.active("system_prompt")) == (0, 0)
    cards.restore(3)  # going back can itself be undone
    assert (cards.words("find"), cards.words("system_prompt")) == ("f2", "s1")
    assert [h["change"] for h in cards.history()] == list(range(7))
    with pytest.raises(CardError):
        cards.restore(99)


def test_words_and_vector_travel_together(cards):
    torch = pytest.importorskip("torch")
    vector = torch.randn(4, 8)
    cards.use("find", cards.save("find", "words", vector=vector, model="m"))
    cards.use("find", cards.save("find", "words only"))
    assert cards.vector("find") is None
    cards.rollback("find")
    assert cards.words("find") == "words" and torch.equal(torch.tensor(cards.vector("find")), vector)
    about = cards.version("find").vector
    assert about["shape"] == [4, 8] and about["model"] == "m"
    from safetensors.torch import load_file
    assert cards.volume.joinpath("in_use/find.v0001.safetensors").exists()
    path = next((cards.volume / "all").rglob("*.safetensors"))
    assert torch.equal(load_file(path)["card"], vector)  # other tools can read it too
    path.write_bytes(path.read_bytes()[:-1] + b"\x01")
    with pytest.raises(CardError, match="damaged"):
        cards.vector("find")


@pytest.mark.parametrize("bad", [
    {"text": "  "}, {"text": "x", "vector": [[1.0]]}, {"text": "x", "vector": [[1.0], [1.0, 2.0]], "model": "m"},
    {"text": "x", "vector": [], "model": "m"}])
def test_incomplete_versions_are_refused(cards, bad):
    with pytest.raises(CardError):
        cards.save("find", **bad)
    assert cards.versions("find") == [0]


def test_packing_again_keeps_versions_but_not_for_a_rewritten_prompt(cards, tmp_path):
    cards.use("find", cards.save("find", "learned"))
    cards.use("system_prompt", cards.save("system_prompt", "learned too"))
    source = tmp_path / "agent"
    (source / "a.py").write_text(CODE.replace("careful helper", "very careful helper"))
    write_build(source, tmp_path / "build", make_plan(source, tmp_path / "build"))
    again = nightshift.load(tmp_path / "build")
    assert again.words("find") == "learned"
    assert again.words("system_prompt") == "You are a very careful helper."
    with pytest.raises(CardError, match="system_prompt"):
        again.restore(2)
    assert again.words("find") == "learned"  # refused before anything moved
    again.restore(1)


def test_history_survives_a_crash(cards):
    cards.use("find", cards.save("find", "one"))
    with (cards.volume / "history.jsonl").open("a") as f:
        f.write('{"time": 1, "wh')
    cards.use("find", cards.save("find", "two"))
    assert [h["change"] for h in cards.history()] == [0, 1, 2]


def test_release_has_the_words_and_no_references(cards, tmp_path):
    new = 'Reply like {"a": 1}, and "quote" it.\nSecond line.'
    cards.use("answer_prompt", cards.save("answer_prompt", new))
    cards.use("find", cards.save("find", new))
    cards.release(tmp_path / "dist")
    code = (tmp_path / "dist/a.py").read_text()
    assert "nightshift" not in code and not (tmp_path / "dist/nightshift_cards").exists()
    space = {}
    exec(code.replace("from tools import tool", "tool = lambda f: f"), space)
    assert space["ANSWER_PROMPT"].format(q="Why?") == new + "\nWhy?\nReply with one word only."
    assert space["find"].__doc__ == new and space["SYSTEM_PROMPT"] == "You are a careful helper."
    with pytest.raises(CardError):
        cards.release(tmp_path / "dist")  # not empty
    with pytest.raises(CardError):
        cards.release(tmp_path / "build/inside")


def test_release_with_no_changes_gives_your_own_code_back(tmp_path):
    source = Path(__file__).parent / "agents/support_bot"
    write_build(source, tmp_path / "build", make_plan(source, tmp_path / "build"))
    nightshift.load(tmp_path / "build").release(tmp_path / "dist")

    def code(path):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):  # the indents inside docstrings are tidied
            if isinstance(node, ast.FunctionDef) and ast.get_docstring(node):
                node.body[0].value.value = ast.get_docstring(node)
        return ast.dump(tree)

    for name in ("app.py", "texts.py"):
        assert code(tmp_path / "dist" / name) == code(source / name)


def test_commands(cards, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "new.txt").write_text("Find a thing fast.\n")

    def run(*words):
        code = main(list(words))
        return code, capsys.readouterr()

    assert run("save", "find", "new.txt", "--note", "shorter")[0] == 0
    assert "on version 0, newest is 1" in run("list")[1].out
    assert run("use", "find", "1")[0] == 0
    assert run("show", "find")[1].out == "Find a thing fast.\n"
    assert run("show", "find", "0")[1].out == "Find a thing by name.\n"
    assert "+Find a thing fast." in run("diff", "find", "0", "1")[1].out
    assert "*   1  words" in run("list", "find")[1].out
    assert "find to version 1" in run("history")[1].out
    assert "version 0" in run("rollback", "find")[1].out
    assert run("restore", "1")[0] == 0
    assert run("release")[0] == 0 and "Find a thing fast." in (tmp_path / "dist/a.py").read_text()
    for wrong in (["use", "find", "9"], ["show", "nope"], ["rollback", "system_prompt"], ["restore", "50"]):
        code, out = run(*wrong)
        assert code == 2 and out.err.startswith("nightshift: ") and "Traceback" not in out.err


def test_frozen(cards, monkeypatch):
    cards.save("find", "one")
    monkeypatch.setenv("NIGHTSHIFT_FROZEN", "1")
    for change in (lambda: cards.use("find", 1), lambda: cards.save("find", "two")):
        with pytest.raises(CardError):
            change()


def test_only_in_use_is_needed_to_run(cards, tmp_path):
    """So git and Docker can ignore every other version."""
    for i in range(1, 4):
        cards.use("find", cards.save("find", f"v{i}", vector=[[float(i)]], model="m"))
    cards.rollback("find")
    shutil.copytree(cards.volume / "in_use", tmp_path / "shipped/in_use")
    assert len(list((tmp_path / "shipped/in_use").iterdir())) == 2  # one version, not three
    shipped = nightshift.load(tmp_path / "build", tmp_path / "shipped")
    assert (shipped.active("find"), shipped.words("find"), shipped.vector("find")) == (2, "v2", [[2.0]])
    assert shipped.save("find", "new") == 3
    assert cards.versions("find") == [0, 1, 2, 3]  # going back deleted nothing


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
def test_the_ignore_lines_in_the_readme(cards, tmp_path):
    import subprocess
    cards.use("find", cards.save("find", "v1"))
    (cards.volume / "log").mkdir()
    (cards.volume / "log/a.jsonl").write_text("private")
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    git("init", "-q")
    git("add", "nightshift_versions")
    assert "log/" not in git("ls-files")  # users' questions stay out even without the lines
    git("rm", "-rq", "--cached", "nightshift_versions")
    lines = [x for x in (Path(__file__).parent.parent / "README.md").read_text().splitlines()
             if x.lstrip("!").startswith("nightshift_versions/")]
    assert len(lines) == 2
    (tmp_path / ".gitignore").write_text("\n".join(lines))
    git("add", "nightshift_versions")
    assert git("ls-files").split() == ["nightshift_versions/in_use/find.json"]
