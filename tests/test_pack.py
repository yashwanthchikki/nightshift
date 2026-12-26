import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nightshift.cards import Card, CardStore
from nightshift.cli import main
from nightshift.gateway import RUN_HEADER, Gateway
from nightshift.pack import make_plan, rewrite, write_build
from nightshift.versions import Versions

HERE = Path(__file__).parent


def pack(tmp_path, code, **options):
    source = tmp_path / "agent"
    source.mkdir(exist_ok=True)
    (source / "a.py").write_bytes(code if isinstance(code, bytes) else code.encode())
    plan = make_plan(source, tmp_path / "build", **options)
    write_build(source, tmp_path / "build", plan)
    return plan, (tmp_path / "build/a.py").read_text(encoding="utf-8")


def texts(plan):
    return {c.name: c.text for c in plan.cards}


@pytest.mark.parametrize("code,want", [
    ('PROMPT = "You are a careful helper."', "You are a careful helper."),
    ('self.system_prompt = "You are a careful helper."', "You are a careful helper."),
    ('Agent(instructions="You are a careful helper.")', "You are a careful helper."),
    ('SystemMessage("You are a careful helper.")', "You are a careful helper."),
    ('x = [{"role": "system", "content": "You are a careful helper."}]', "You are a careful helper."),
    ('x = [("system", "You are a careful helper.")]', "You are a careful helper."),
    ('P_PROMPT = ("You are a "\n  "careful helper.")', "You are a careful helper."),
    ('PROMPT = \'Reply like {"a": {"b": 1}} please.\'', 'Reply like {"a": {"b": 1}} please.')])
def test_places_where_prompts_live(tmp_path, code, want):
    plan, new = pack(tmp_path, code)
    assert list(texts(plan).values()) == [want]
    assert plan.cards[0].reference in new and "careful" not in new


@pytest.mark.parametrize("code", [
    'PROMPT = f"You are {name} the careful helper."',
    'PROMPT = "You are a careful " + kind + " helper."',
    'PROMPT = "You are the careful helper %s of us." % name',
    'PROMPT = "Reply with {{x}} for {name} every time."'])
def test_text_that_is_not_clearly_fixed_is_left_and_listed(tmp_path, code):
    plan, new = pack(tmp_path, code)
    assert not plan.cards and len(plan.left_alone) == 1 and new == code


def test_ordinary_text_is_not_touched(tmp_path):
    code = 'system = "linux"\nprompt_file = "a.txt"\ndef f():\n    "Just a normal function docstring here."\n'
    plan, new = pack(tmp_path, code)
    assert not plan.cards and not plan.left_alone and new == code


def test_template_keeps_its_blanks(tmp_path):
    plan, new = pack(tmp_path, 'PROMPT = "Answer the question well.\\n{q}\\nReply with one word only."')
    space = {}
    exec(new, space)
    store = CardStore(tmp_path / "build/nightshift_cards")
    assert store.fill(space["PROMPT"].format(q="Why?")) == "Answer the question well.\nWhy?\nReply with one word only."


def test_docstring_keeps_its_argument_list(tmp_path):
    code = '@tool\ndef f(x):\n    """Find a thing.\n\n    Args:\n        x: The thing.\n    """\n'
    plan, new = pack(tmp_path, code)
    assert texts(plan) == {"f": "Find a thing."} and "Args:\\n    x: The thing." in new


def test_include_and_skip(tmp_path):
    code = 'ROUTER = "' + "word " * 12 + '"\nA_PROMPT = "You are a careful helper."'
    plan, _ = pack(tmp_path, code)
    assert set(texts(plan)) == {"a_prompt"} and "--include ROUTER" in plan.left_alone[0]
    plan, _ = pack(tmp_path, code, include={"ROUTER"}, skip={"A_PROMPT"})
    assert set(texts(plan)) == {"router"}
    with pytest.raises(ValueError):
        pack(tmp_path, code, include={"NOPE"})


@pytest.mark.parametrize("raw", [
    'x = "é"; PROMPT = "Räume müssen früh gebucht werden."; y = "ü"\n'.encode(),
    b"\xef\xbb\xbf" + 'PROMPT = "Räume müssen früh gebucht werden."\r\nz = 1\r\n'.encode(),
    '# coding: latin-1\nPROMPT = "Räume müssen früh gebucht werden."\ny = "ü"\n'.encode("latin-1")])
def test_other_languages_and_line_endings(tmp_path, raw):
    source = tmp_path / "agent"
    source.mkdir()
    (source / "a.py").write_bytes(raw)
    plan = make_plan(source, tmp_path / "b")
    new = rewrite(raw, plan.files[Path("a.py")])
    space = {}
    exec(compile(new, "a", "exec"), space)
    assert plan.cards[0].text == "Räume müssen früh gebucht werden."
    assert space["PROMPT"] == plan.cards[0].reference


def test_source_is_safe(tmp_path):
    code = 'PROMPT = "You are a careful helper."'
    pack(tmp_path, code)
    assert (tmp_path / "agent/a.py").read_text() == code
    plan = make_plan(tmp_path / "agent", tmp_path / "build")
    (tmp_path / "other").mkdir()
    (tmp_path / "other/mine.txt").write_text("keep")
    for out in (tmp_path / "agent", tmp_path, tmp_path / "other"):
        with pytest.raises(ValueError):
            write_build(tmp_path / "agent", out, plan)
    assert (tmp_path / "other/mine.txt").exists()
    with pytest.raises(ValueError):  # packing a build again
        write_build(tmp_path / "build", tmp_path / "build2", plan)


# The gateway


@pytest.fixture
def model():
    """A stand-in model server. It asks for a tool once, then answers."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body, dict(self.headers)))
            text = {"role": "assistant", "content": "All good."}
            if body.get("tools") and body["messages"][-1]["role"] != "tool":
                text = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "find_order", "arguments": '{"city": "Pune"}'}}]}
            base = {"id": "1", "created": 0, "model": "any"}
            self.send_response(200)
            if body.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ("All ", "good."):
                    part = {**base, "object": "chat.completion.chunk", "choices": [
                        {"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(part)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({**base, "object": "chat.completion", "choices": [
                    {"index": 0, "message": text, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    server.shutdown()
    server.server_close()


@pytest.fixture
def gateway(tmp_path, model):
    CardStore.create(tmp_path / "image", [Card("a", "Say hello.")])
    g = Gateway(Versions(tmp_path / "image", tmp_path / "volume"), model[0]).start()
    yield g
    g.shutdown()
    g.server_close()


def post(url, body, **headers):
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request) as reply:
            return reply.status, reply.read().decode(), reply.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def ask(gateway, text, **headers):
    return post(gateway.url + "/chat/completions", {"messages": [{"role": "user", "content": text}]}, **headers)


def test_gateway_swaps_logs_and_takes_feedback(gateway, model):
    ref = gateway.store.originals["a"].reference
    status, _, headers = ask(gateway, ref, Authorization="Bearer secret-123")
    path, body, sent = model[1][0]
    assert status == 200 and path == "/v1/chat/completions"
    assert body["messages"][0]["content"] == "Say hello." and sent["Authorization"] == "Bearer secret-123"
    run_id = headers[RUN_HEADER]
    # The log is written just after the reply is sent.
    for _ in range(100):
        logs = list((gateway.store.volume / "log").glob("*.jsonl"))
        if logs and logs[0].read_text():
            break
        threading.Event().wait(0.02)
    entry = json.loads(logs[0].read_text())
    assert (entry["run_id"], entry["cards"], entry["status"]) == (run_id, {"a": 0}, 200)
    assert "secret-123" not in logs[0].read_text()
    root = gateway.url.removesuffix("/v1")
    assert post(root + "/nightshift/feedback", {"run_id": run_id, "good": False})[0] == 200
    assert gateway.feedback.read() == {run_id: False}
    assert post(root + "/nightshift/feedback", {"run_id": run_id, "good": "yes"})[0] == 400


def test_a_new_card_is_used_at_once(gateway, model):
    ref = gateway.store.originals["a"].reference
    gateway.store.use("a", gateway.store.save("a", "Say hello warmly."))
    ask(gateway, ref)
    assert model[1][-1][1]["messages"][0]["content"] == "Say hello warmly."


def test_a_bare_reference_never_reaches_the_model(gateway, model):
    status, text, _ = ask(gateway, "[[nightshift:gone:00000000]]")
    assert status == 500 and "gone" in text and not model[1]


def test_one_id_can_join_several_calls(gateway):
    assert ask(gateway, "hi", **{RUN_HEADER: "run-7"})[2][RUN_HEADER] == "run-7"
    assert ask(gateway, "hi", **{RUN_HEADER: "bad id!"})[0] == 400


def test_old_logs_are_deleted(gateway):
    folder = gateway.store.volume / "log"
    folder.mkdir(parents=True)
    (folder / "2001-01-01.jsonl").write_text("old")
    gateway.calls.add({"x": 1})
    assert len(list(folder.iterdir())) == 1 and not (folder / "2001-01-01.jsonl").exists()


def test_model_server_down(tmp_path):
    CardStore.create(tmp_path / "image", [Card("a", "Say hello.")])
    g = Gateway(CardStore(tmp_path / "image"), "http://127.0.0.1:9/v1").start()
    assert ask(g, "hi")[0] == 502
    g.shutdown()
    g.server_close()


# Whole agents


def quoted(*parts):
    return " ".join(f'"{p}"' for p in parts)


def test_langgraph_agent_from_start_to_finish(tmp_path, model, capfd):
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_openai")
    pytest.importorskip("langchain")
    source, out, volume = tmp_path / "bot", tmp_path / "build", tmp_path / "volume"
    shutil.copytree(HERE / "agents/support_bot", source)
    check = quoted(sys.executable, "app.py", "Any orders in Pune?")
    code = main(["pack", str(source), "--out", str(out), "--yes", "--check", check, "--upstream", model[0]])
    text = capfd.readouterr().out
    assert code == 0, text
    assert "CHECK PASSED: all 3 requests are identical. 6 of 6 cards were used." in text
    assert "TODAY_PROMPT: put together while the agent runs" in text

    # Change one card, then start the container again: the lesson is still there.
    store = Versions(out / "nightshift_cards", volume)
    store.use("system_prompt", store.save("system_prompt", "Learned words."))
    for _ in range(2):
        model[1].clear()
        done = subprocess.run(
            [sys.executable, "-m", "nightshift.cli", "exec", "--cards", "nightshift_cards", "--volume",
             str(volume), "--upstream", model[0], "--port", "0", "--", sys.executable, "app.py", "Orders?"],
            cwd=out, capture_output=True, text=True)
        assert done.returncode == 0 and done.stdout.strip() == "All good.", done.stderr
        assert model[1][0][1]["messages"][0]["content"] == "Learned words."
        assert not any("[[nightshift" in json.dumps(body) for _, body, _ in model[1])


def test_our_own_sql_agent(tmp_path, capfd):
    source = tmp_path / "agent"
    source.mkdir()
    shutil.copytree(HERE.parent / "nightshift", source / "nightshift", ignore=shutil.ignore_patterns("__pycache__"))
    (source / "c.json").write_text(json.dumps({
        "data": {"kind": "toy"}, "model": {"kind": "server", "name": "m"}, "agent": {"max_tables": 2}}))
    check = f"rm -rf runs && {quoted(sys.executable, '-m', 'nightshift.run', 'c.json')}"
    names = "ROUTER,TABLE_PICKER,PLANNER,SQL_WRITER"
    code = main(["pack", str(source), "--out", str(tmp_path / "b"), "--yes", "--include", names, "--check", check])
    text = capfd.readouterr().out
    assert code == 0, text
    assert "CHECK PASSED" in text


def test_check_catches_a_changed_request(tmp_path, capfd):
    """This agent reads its own prompt, so packing it changes what it does."""
    source = tmp_path / "agent"
    source.mkdir()
    (source / "a.py").write_text(
        "import json, os, urllib.request\n"
        "PROMPT = 'You are a careful helper.'\n"
        "body = {'text': PROMPT, 'length': len(PROMPT)}\n"
        "urllib.request.urlopen(urllib.request.Request(os.environ['OPENAI_BASE_URL'] + '/chat/completions',"
        " json.dumps(body).encode()))\n")
    run = ["pack", str(source), "--out", str(tmp_path / "b"), "--yes", "--check", quoted(sys.executable, "a.py")]
    assert main(run) == 1 and "CHECK FAILED" in capfd.readouterr().out
    assert main([*run, "--check", quoted(sys.executable, "-c", "pass")]) == 1
    assert "no request arrived" in capfd.readouterr().out


def test_exec_passes_on_the_exit_code_and_warns(tmp_path):
    CardStore.create(tmp_path / "image", [Card("a", "Say hello.")])
    done = subprocess.run(
        [sys.executable, "-m", "nightshift.cli", "exec", "--cards", str(tmp_path / "image"),
         "--volume", str(tmp_path / "volume"), "--upstream",
         "http://127.0.0.1:9/v1", "--port", "0", "--", sys.executable, "-c", "raise SystemExit(7)"],
        capture_output=True, text=True, env=os.environ)
    assert done.returncode == 7 and "never called the model" in done.stderr
