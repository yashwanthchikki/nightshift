import json
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import nightshift
from nightshift.cli import main
from nightshift.pack import make_plan, write_build
from nightshift.train import Test as Case
from nightshift.train import Trainer, contains, read_tests, split_tests

AGENT = '''
import json, os, sys, urllib.request

PLAN_PROMPT = "Plan how to answer the question."
MATH_PROMPT = "Work out the sum for the user."


def call(system, user):
    body = {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    request = urllib.request.Request(os.environ["OPENAI_BASE_URL"] + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"]


call(PLAN_PROMPT, sys.argv[1])
print(call(MATH_PROMPT, sys.argv[1]))
'''
TESTS = [(f"{a}+{b}", str(a + b)) for a, b in [(1, 1), (2, 2), (3, 3), (4, 4), (50, 51), (60, 61), (70, 71), (80, 81)]]


class FakeModel:
    """Adds well only below 100, unless its prompt says CAREFUL. `rewrite` writes new prompts."""

    def __init__(self, rewrite, delay=0.0):
        self.rewrite, self.asked = rewrite, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = body["messages"]
                if "You improve one prompt" in messages[0]["content"]:
                    time.sleep(delay)
                    outer.asked.append(messages[0]["content"])
                    text = outer.rewrite(messages[0]["content"], body.get("seed", 0))
                else:
                    system, question = messages[0]["content"], messages[1]["content"]
                    a, b = map(int, question.split("+"))
                    ok = a + b < 100 or "CAREFUL" in system
                    if "HARMFUL" in system:
                        ok = question in outer.learned
                    text = str(a + b) if ok else "no idea"
                data = json.dumps({"choices": [{"message": {"content": text}}], "usage": {}}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "agent"
    source.mkdir()
    (source / "a.py").write_text(AGENT)
    write_build(source, tmp_path / "build", make_plan(source, tmp_path / "build"))
    tests = tmp_path / "tests.jsonl"
    tests.write_text("\n".join(json.dumps({"question": q, "answer": a}) for q, a in TESTS))
    return nightshift.load(tmp_path / "build"), tests, f"{sys.executable} a.py"


def only_math(prompt, seed):
    if "Work out the sum" in prompt:
        return "<prompt>Work out the sum. Be CAREFUL.</prompt>"
    return "<prompt>Plan well how to answer it.</prompt>"


def test_it_finds_the_prompt_to_change_and_waits_for_you(setup):
    cards, tests, ask = setup
    said = []
    out = cards.train(tests, ask, FakeModel(only_math).url, tries=1, say=said.append)
    assert out.name == "math_prompt" and out.version == 1 and out.scores == {"learn": 1.0, "check": 1.0}
    assert cards.active("math_prompt") == 0 and cards.versions("plan_prompt") == [0]
    assert len(cards.history()) == 1  # saved, but the agent has not changed
    cards.use(out.name, out.version)
    assert "CAREFUL" in cards.words("math_prompt")
    again = cards.train(tests, ask, FakeModel(only_math).url, say=said.append)
    assert again.version is None and "no steady mistake" in again.message


def test_a_wording_that_only_fits_the_learning_half_is_refused(setup):
    cards, tests, ask = setup
    model = FakeModel(lambda p, s: "<prompt>HARMFUL words here.</prompt>")
    model.learned = {t.question for t in split_tests(read_tests(tests))[0]}
    out = cards.train(tests, ask, model.url, tries=1, say=lambda s: None)
    assert out.version is None and "worse on questions it had not seen" in out.message
    assert cards.versions("math_prompt") == [0]


@pytest.mark.parametrize("reply", ["no tags", "<prompt></prompt>", "<prompt>50+51 is 101. CAREFUL</prompt>",
                                   "<prompt>CAREFUL " + "x" * 2000 + "</prompt>"])
def test_unusable_wordings_are_dropped(setup, reply):
    cards, tests, ask = setup
    out = cards.train(tests, ask, FakeModel(lambda p, s: reply).url, tries=1, say=lambda s: None)
    assert out.version is None


def test_power_cut_during_training_changes_nothing(setup):
    cards, tests, ask = setup
    model = FakeModel(only_math, delay=30)
    p = subprocess.Popen([sys.executable, "-m", "nightshift.cli", "train", "--build", str(cards.image.parent),
                          "--tests", str(tests), "--ask", ask, "--upstream", model.url, "--use"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if line.startswith("Now:"):
            break
    p.send_signal(signal.SIGKILL)
    p.wait()
    after = nightshift.load(cards.image.parent)
    assert all(after.versions(n) == [0] and after.active(n) == 0 for n in after.originals)


def test_restarting_the_agent_never_trains_or_switches(setup):
    cards, tests, ask = setup
    cards.use("math_prompt", cards.save("math_prompt", "in use"))
    cards.save("math_prompt", "newer, not chosen")
    model = FakeModel(only_math)
    for _ in range(3):
        subprocess.run([sys.executable, "-m", "nightshift.cli", "exec", "--upstream", model.url, "--port", "0",
                        "--", sys.executable, "a.py", "1+1"], cwd=cards.image.parent, check=True, capture_output=True)
    assert cards.words("math_prompt") == "in use" and cards.versions("math_prompt") == [0, 1, 2]
    assert not model.asked and len(cards.history()) == 2


def test_the_command(setup, capsys, monkeypatch):
    cards, tests, ask = setup
    monkeypatch.chdir(cards.image.parent.parent)
    line = ["train", "--tests", str(tests), "--ask", ask, "--upstream", FakeModel(only_math).url, "--tries", "1"]
    assert main(line) == 0
    assert "nightshift use math_prompt 1" in capsys.readouterr().out and cards.active("math_prompt") == 0
    assert main([*line, "--use"]) == 0 and cards.active("math_prompt") == 2
    monkeypatch.setenv("NIGHTSHIFT_FROZEN", "1")
    assert main(line) == 2 and "frozen" in capsys.readouterr().err


def test_broken_agent_is_reported(setup):
    cards, tests, _ = setup
    with pytest.raises(ValueError, match="could not answer"):
        cards.train(tests, f"{sys.executable} missing.py", FakeModel(only_math).url, say=lambda s: None)


def test_own_judge(setup):
    cards, tests, ask = setup
    from nightshift.train import judge_with
    judge = judge_with(f"{sys.executable} -c \"import json,sys; d=json.load(sys.stdin); sys.exit(d['got'] != d['answer'])\"")
    assert judge(Case("q", "a"), "a") and not judge(Case("q", "a"), "b")


@pytest.mark.parametrize("answer,got,ok", [("5", "It is 5.", True), ("5", "It is 15", False), ("New  Delhi", "new delhi!", True)])
def test_contains(answer, got, ok):
    assert contains(answer, got) is ok


def test_bad_test_files(tmp_path):
    path = tmp_path / "t.jsonl"
    for text in ('{"question": "a"}', '{"question": "a", "answer": "1"}\n' * 8, '{"question": "a", "answer": "1"}', "["):
        path.write_text(text)
        with pytest.raises(ValueError):
            read_tests(path)
