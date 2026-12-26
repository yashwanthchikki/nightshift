"""Checks the server client against a small stand-in for an OpenAI-style server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from nightshift.agent.model import ModelError, ToyModel
from nightshift.agent.server import ServerModel
from nightshift.run import run_benchmark


@pytest.fixture
def serve():
    servers = []

    def start(answer):
        """answer(body) returns (status, reply)."""
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((body, dict(self.headers)))
                status, reply = answer(body)
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/v1", seen

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def reply(text, tokens=None):
    choice = {"message": {"content": text}}
    if tokens:
        choice["logprobs"] = {"content": [
            {"token": t, "top_logprobs": [{"token": k, "logprob": v} for k, v in top.items()]}
            for t, top in tokens]}
    return 200, {"choices": [choice], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}


def test_scores_come_from_the_likely_tokens(serve):
    url, seen = serve(lambda b: reply("B", [("B", {"B": -0.1, " A": -2.0, "A": -3.0, "x": -4.0})]))
    got = ServerModel(url, "m").score("p", ["A", "B", "C"])
    assert got.scores == [-2.0, -0.1, -3.0] and got.prompt_tokens == 7
    assert seen[0][0]["temperature"] == 0


def test_a_label_cut_into_two_tokens_uses_the_written_reply(serve):
    url, _ = serve(lambda b: reply("AB", [("A", {"A": -0.1, "B": -3.0}), ("B", {"B": 0.0})]))
    assert ServerModel(url, "m").score("p", ["A", "B", "AB"]).scores == [0, 0, 1]


def test_server_without_logprobs(serve):
    def answer(body):
        return (400, {"error": "logprobs not supported"}) if "logprobs" in body else reply("**C**.")

    url, seen = serve(answer)
    model = ServerModel(url, "m")
    assert model.score("p", ["A", "B", "C"]).scores == [0, 0, 1]
    model.score("p", ["A", "B", "C"])
    assert len(seen) == 3  # it does not ask for logprobs again


@pytest.mark.parametrize("text", ["", "I think it is", "Z", "<think>maybe A"])
def test_a_reply_that_is_not_a_label_is_an_error(serve, text):
    url, _ = serve(lambda b: reply(text))
    with pytest.raises(ModelError):
        ServerModel(url, "m").score("p", ["A", "B"])


def test_too_long_fails_one_question_but_a_wrong_name_stops_the_run(serve):
    url, _ = serve(lambda b: (400, {"error": "too long"}))
    with pytest.raises(ModelError):
        ServerModel(url, "m").score("p", ["A"])
    url, _ = serve(lambda b: (404, {"error": "no such model"}))
    with pytest.raises(ConnectionError):
        ServerModel(url, "m").write("p", 5)


def test_busy_server_is_tried_again_and_a_dead_one_stops_the_run(serve, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    answers = iter([(503, {}), reply("ok")])
    url, _ = serve(lambda b: next(answers))
    assert ServerModel(url, "m").write("p", 5).text == "ok"
    with pytest.raises(ConnectionError):
        ServerModel("http://127.0.0.1:9/v1", "m").write("p", 5)


def test_key_is_sent_but_never_saved(serve, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-123")
    toy = ToyModel()

    def answer(body):
        prompt = body["messages"][0]["content"]
        if "Reply with the label" not in prompt:
            return reply(toy.write(prompt, 0).text)
        labels = [line.split(":")[0] for line in prompt.splitlines() if line[:1].isupper() and line[1:2] == ":"]
        scores = toy.score(prompt, labels).scores
        best = labels[scores.index(max(scores))]
        return reply(best, [(best, dict(zip(labels, scores)))])

    url, seen = serve(answer)
    config = {"data": {"kind": "toy", "folder": str(tmp_path / "db")},
              "model": {"kind": "server", "base_url": url, "name": "m", "api_key_env": "MY_KEY"},
              "agent": {"max_tables": 2}}
    summary = run_benchmark(config, "learn", tmp_path / "out")
    assert summary["correct"] == 0.7143  # the same as running the toy model directly
    assert seen[0][1]["Authorization"] == "Bearer secret-123"
    assert not any("secret-123" in f.read_text() for f in (tmp_path / "out").iterdir())
