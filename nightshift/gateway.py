"""Sits between the agent and the model, and swaps references for cards.

The agent changes only its model address. Everything else passes through untouched, including
streaming. If a reference has no card, the request is refused and never reaches the model.
"""

from __future__ import annotations

import http.client
import json
import re
import sys
import threading
import time
import uuid
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .cards import CardError, CardStore
from .feedback import FeedbackLog

RUN_HEADER = "X-Nightshift-Run"
_KEEP = {"authorization", "content-type", "accept", "user-agent", "openai-organization",
         "openai-project", "api-key", "x-api-key"}


class CallLog:
    """One file a day. Old days are deleted, because these files hold users' questions."""

    def __init__(self, folder: Path, keep_days: int = 30):
        self.folder, self.keep_days = folder, keep_days
        self.lock = threading.Lock()
        self.cleaned: date | None = None

    def add(self, entry: dict) -> None:
        today = date.today()
        with self.lock:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                if self.cleaned != today:
                    self.cleaned = today
                    for old in self.folder.glob("????-??-??.jsonl"):
                        if date.fromisoformat(old.stem) < today - timedelta(days=self.keep_days):
                            old.unlink()
                with (self.folder / f"{today}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except (OSError, ValueError) as e:  # a full disk must not stop the agent
                print(f"nightshift: could not write the log: {e}", file=sys.stderr)


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, store: CardStore, upstream: str, host: str = "127.0.0.1", port: int = 0,
                 keep_days: int = 30, on_request: Callable[[str, dict], None] | None = None):
        self.store = store
        self.upstream = urlsplit(upstream.rstrip("/"))
        if self.upstream.scheme not in ("http", "https") or not self.upstream.netloc:
            raise ValueError(f"not a web address: {upstream}")
        self.calls = CallLog(store.volume / "log", keep_days) if store.volume and keep_days else None
        self.feedback = FeedbackLog(store.volume / "feedback.jsonl") if store.volume else None
        self.on_request = on_request
        self.used: set[str] = set()  # cards seen since the start
        self.requests = 0
        super().__init__((host, port), _Handler)

    @property
    def url(self) -> str:
        return f"http://{self.server_address[0]}:{self.server_port}/v1"

    def start(self) -> "Gateway":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


class _Handler(BaseHTTPRequestHandler):
    server: Gateway

    def log_message(self, *_) -> None:
        pass

    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        print(f"nightshift: {message}", file=sys.stderr)
        self._reply(status, {"error": {"message": f"nightshift: {message}", "type": "nightshift_error"}})

    def do_GET(self) -> None:
        if self.path == "/nightshift/health":
            self._reply(200, {"ok": True, "cards": len(self.server.store.originals)})
        else:
            self._forward(None)

    def do_POST(self) -> None:
        if "Content-Length" not in self.headers:
            return self._error(411, "the request has no Content-Length")
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/nightshift/feedback":
            return self._feedback(raw)
        self._forward(raw)

    def _feedback(self, raw: bytes) -> None:
        if self.server.feedback is None:
            return self._error(503, "there is no volume to keep feedback on")
        try:
            vote = json.loads(raw)
            if not isinstance(vote["run_id"], str):
                raise TypeError("run_id must be text")
            self.server.feedback.add(vote["run_id"], vote["good"])
        except (ValueError, KeyError, TypeError) as e:
            return self._error(400, f'send {{"run_id": "...", "good": true}} ({e!r})')
        self._reply(200, {"ok": True})

    def _forward(self, raw: bytes | None) -> None:
        started = time.time()
        run_id = self.headers.get(RUN_HEADER) or uuid.uuid4().hex
        if not re.fullmatch(r"[\w.\-]{1,100}", run_id):
            return self._error(400, f"{RUN_HEADER} has characters that are not allowed")
        used: set[str] = set()
        body = None
        if raw:
            try:
                body = json.loads(raw)
            except ValueError:
                if b"[[nightshift:" in raw:
                    return self._error(500, "found a reference in a request that is not JSON")
            if body is not None:
                try:
                    filled = self.server.store.fill(body, used)
                except CardError as e:
                    return self._error(500, str(e))
                if used:
                    body, raw = filled, json.dumps(filled, ensure_ascii=False).encode()
        self.server.requests += 1
        self.server.used |= used
        if self.server.on_request and body is not None:
            self.server.on_request(self.path, body)

        up = self.server.upstream
        kind = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        path = up.path + re.sub(r"^/v1(?=/|$)", "", self.path)
        headers = {k: v for k, v in self.headers.items() if k.lower() in _KEEP}
        conn = kind(up.netloc, timeout=600)
        try:
            conn.request(self.command, path, raw, headers)
            reply = conn.getresponse()
        except OSError as e:
            conn.close()
            return self._error(502, f"no answer from the model server at {up.geturl()} ({e})")
        got = []
        try:
            # No length is sent, so the end of the connection marks the end of the answer.
            self.send_response(reply.status)
            self.send_header("Content-Type", reply.getheader("Content-Type", "application/json"))
            self.send_header(RUN_HEADER, run_id)
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := reply.read1(65536):
                got.append(chunk)
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass  # the agent hung up, or the model server did
        finally:
            conn.close()
        if self.server.calls and body is not None:
            self.server.calls.add({
                "run_id": run_id, "time": started, "seconds": round(time.time() - started, 3),
                "path": self.path, "cards": {n: self.server.store.active(n) for n in sorted(used)},
                "status": reply.status, "request": body,
                "response": b"".join(got).decode("utf-8", "replace")})
