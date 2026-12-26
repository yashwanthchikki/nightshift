"""The nightshift command."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cards import CardError, CardStore
from .gateway import Gateway
from .pack import CARDS_FOLDER, make_plan, write_build


def _names(values: list[str] | None) -> set[str]:
    return {n.strip() for v in values or [] for n in v.split(",") if n.strip()}


def _pack(a: argparse.Namespace) -> int:
    source, out = a.agent.resolve(), a.out.resolve()
    if not source.is_dir():
        raise ValueError(f"{a.agent} is not a folder")
    plan = make_plan(source, out, _names(a.include), _names(a.skip))
    print(f"\n{len(plan.cards)} prompts will become cards:")
    for c in plan.cards:
        first = " ".join(c.text.split())
        print(f"  {c.name:28} {c.where:28} {first[:60]}{'...' if len(first) > 60 else ''}")
    if plan.left_alone:
        print(f"\nLeft alone ({len(plan.left_alone)}):")
        for line in plan.left_alone:
            print(f"  {line}")
    if not plan.cards:
        print("\nNothing to pack.")
        return 1
    if a.dry_run:
        return 0
    if not a.yes:
        if not sys.stdin.isatty():
            raise ValueError("add --yes to accept this list without being asked")
        if input("\nPack these? [y/N] ").strip().lower() not in ("y", "yes"):
            return 1
    write_build(source, out, plan)
    print(f"\nPacked into {a.out}. Your own code was not changed.")
    if not a.check:
        print("NOT CHECKED: add --check \"<command that asks your agent a question>\" to prove that "
              "the packed agent sends the model exactly the same requests.")
        return 0
    return _check(a, source, out)


class _FixedReply(BaseHTTPRequestHandler):
    """Stands in for the model during a check, when no real one is given."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        message = {"role": "assistant", "content": "OK"}
        reply = {"id": "check", "object": "chat.completion", "created": 0, "model": "check",
                 "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        self.send_response(200)
        if body.get("stream"):
            part = {**reply, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]}
            data = f"data: {json.dumps(part)}\n\ndata: [DONE]\n\n".encode()
            self.send_header("Content-Type", "text/event-stream")
        else:
            data = json.dumps(reply).encode()
            self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_) -> None:
        pass


def _agent_env(url: str) -> dict[str, str]:
    env = {**os.environ, "OPENAI_BASE_URL": url, "OPENAI_API_BASE": url, "NIGHTSHIFT_URL": url}
    env.setdefault("OPENAI_API_KEY", "none")
    return env


def _record(command: str, folder: Path, store: CardStore, upstream: str) -> tuple[list, Gateway]:
    seen: list = []
    gateway = Gateway(store, upstream, on_request=lambda path, body: seen.append((path, body))).start()
    try:
        done = subprocess.run(command, shell=True, cwd=folder, env=_agent_env(gateway.url),
                              capture_output=True, text=True)
    finally:
        gateway.shutdown()
        gateway.server_close()
    if done.returncode:
        raise ValueError(f"the check command failed in {folder}:\n{(done.stderr or done.stdout)[-1500:]}")
    return seen, gateway


def _check(a: argparse.Namespace, source: Path, out: Path) -> int:
    """Run the same command on both copies and compare what reaches the model."""
    stand_in = None
    if not a.upstream:
        stand_in = ThreadingHTTPServer(("127.0.0.1", 0), _FixedReply)
        threading.Thread(target=stand_in.serve_forever, daemon=True).start()
    upstream = a.upstream or f"http://127.0.0.1:{stand_in.server_port}/v1"
    try:
        store = CardStore(out / CARDS_FOLDER)
        before, _ = _record(a.check, source, store, upstream)
        after, gateway = _record(a.check, out, store, upstream)
        if before != after:
            again, _ = _record(a.check, source, store, upstream)
            if before != again:
                print("\nCHECK NOT POSSIBLE: the original agent sends something different each time, "
                      "such as the date or a random number. Use a command that repeats exactly.")
                return 1
    finally:
        if stand_in:
            stand_in.shutdown()
            stand_in.server_close()
    if not before:
        print("\nCHECK FAILED: no request arrived. Does the agent read its model address from "
              "OPENAI_BASE_URL or NIGHTSHIFT_URL?")
        return 1
    if before != after:
        print(f"\nCHECK FAILED: the packed agent sent {len(after)} requests, the original sent {len(before)}.")
        for i, (b, c) in enumerate(zip(before, after), 1):
            if b != c:
                print(f"First difference, in request {i}:")
                for name, one in (("original", b), ("packed", c)):
                    print(f"  {name}: {json.dumps(one[1], ensure_ascii=False)[:1500]}")
                break
        print("Do not ship this build. You can leave a prompt out with --skip <name>.")
        return 1
    missed = sorted(set(store.originals) - gateway.used)
    print(f"\nCHECK PASSED: all {len(before)} requests are identical. "
          f"{len(gateway.used)} of {len(store.originals)} cards were used.")
    if missed:
        print(f"Never used, so not checked: {', '.join(missed)}")
    return 0


def _store(a: argparse.Namespace) -> CardStore:
    return CardStore(a.cards, a.volume)


def _warn_if_lost(store: CardStore) -> None:
    if store.volume is None:
        print("nightshift: no --volume, so nothing is logged and cards cannot change.", file=sys.stderr)


def _serve(a: argparse.Namespace) -> int:
    store = _store(a)
    _warn_if_lost(store)
    gateway = Gateway(store, a.upstream, a.host, a.port, a.keep_days)
    print(f"nightshift: {len(store.originals)} cards, listening on {gateway.url}", file=sys.stderr)
    try:
        gateway.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _exec(a: argparse.Namespace) -> int:
    """Start the gateway, then the agent, and stop when the agent stops."""
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        raise ValueError("say which command starts the agent, after --")
    store = _store(a)
    _warn_if_lost(store)
    gateway = Gateway(store, a.upstream, "127.0.0.1", a.port, a.keep_days).start()
    child = subprocess.Popen(command, env=_agent_env(gateway.url))
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda number, _: child.send_signal(number))
    code = child.wait()
    if not gateway.requests:
        print("nightshift: WARNING: the agent never called the model through nightshift. If it uses "
              "a fixed address, the model may have been sent bare references.", file=sys.stderr)
    gateway.shutdown()
    return code if code >= 0 else 128 - code


def _cards(a: argparse.Namespace) -> int:
    store = _store(a)
    if a.use:
        name, _, version = a.use.partition("=")
        store.activate(name, int(version))
    for name in store.originals:
        print(f"{name:28} version {store.active(name)} of {store.versions(name)[-1]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nightshift", description=__doc__)
    sub = p.add_subparsers(dest="what", required=True)

    s = sub.add_parser("pack", help="move an agent's prompts into cards, in a copy of its code")
    s.add_argument("agent", type=Path)
    s.add_argument("--out", type=Path, default=Path("build"))
    s.add_argument("--include", action="append", metavar="NAME", help="also take this variable")
    s.add_argument("--skip", action="append", metavar="NAME", help="leave this prompt alone")
    s.add_argument("--dry-run", action="store_true", help="only show the list")
    s.add_argument("--yes", action="store_true", help="accept the list without asking")
    s.add_argument("--check", metavar="COMMAND", help="command that asks the agent a question")
    s.add_argument("--upstream", help="real model to use for the check. Default: a stand-in")
    s.set_defaults(run=_pack)

    def common(s, upstream=True):
        s.add_argument("--cards", type=Path, default=Path(CARDS_FOLDER))
        s.add_argument("--volume", type=Path, help="folder that survives a new container")
        if upstream:
            s.add_argument("--upstream", required=True, help="the model's address, ending in /v1")
            s.add_argument("--keep-days", type=int, default=30, help="how long to keep logs. 0 = no logs")

    s = sub.add_parser("serve", help="run the gateway on its own")
    common(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(run=_serve)

    s = sub.add_parser("exec", help="run the gateway and the agent together")
    common(s)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(run=_exec)

    s = sub.add_parser("cards", help="show the cards, or switch one to another version")
    common(s, upstream=False)
    s.add_argument("--use", metavar="NAME=VERSION", help="0 is the original text")
    s.set_defaults(run=_cards)

    a = p.parse_args(argv)
    try:
        return a.run(a)
    except (CardError, ValueError, RuntimeError) as e:
        print(f"nightshift: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
