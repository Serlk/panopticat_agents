"""Opt-in, per-carrier request attribution. Never a source of approval or billing."""

import json
import re
import socket
import sys
from pathlib import Path
from typing import NamedTuple

# The only code run by the CLI hook is the fixed command below. No hook response,
# transcript, error, assistant text or provider response id crosses the socket.
EVENTS = ("PreModelRequest", "PostModelRequest")
COMMAND = "/usr/bin/python3 -I -S -B /request.py"
CHANNEL = "/run/request.sock"
MAX_CALLS = 64
FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")
SLUG = re.compile(r"(?:gpt-[0-9]+(?:\.[0-9]+)?|o[134])(?:-[a-z0-9]{1,16}){0,6}")
ID = re.compile(r"[A-Za-z0-9_-]{1,96}")


def valid_model(name):
    return (
        isinstance(name, str) and len(name) <= 80 and SLUG.fullmatch(name) is not None
    )


def counts(data):
    if not isinstance(data, dict):
        return None
    values = tuple(data.get(k) for k in FIELDS)
    if not all(type(v) is int and 0 <= v <= 10**12 for v in values):
        return None
    incoming, cached, outgoing = values
    if cached > incoming or not incoming + outgoing:
        return None
    return values


def packet(data):
    if (
        not isinstance(data, dict)
        or data.get("kind") != "sampling"
        or data.get("agent_id")
    ):
        return b"!"
    event = data.get("hook_event_name")
    ids = [data.get(k) for k in ("thread_id", "turn_id", "request_id")]
    model = data.get("model")
    if (
        event not in EVENTS
        or not valid_model(model)
        or not all(isinstance(v, str) and ID.fullmatch(v) for v in ids)
        or type(data.get("attempt_number")) is not int
        or data["attempt_number"] != 1
    ):
        return b"!"
    values = None
    if event == EVENTS[1]:
        values = counts(data.get("token_usage"))
        if data.get("status") != "completed" or not values:
            return b"!"
    return json.dumps([*ids, model, values]).encode()


def send():
    try:
        raw = sys.stdin.buffer.read(16385)
        body = packet(json.loads(raw)) if len(raw) <= 16384 else b"!"
    except (ValueError, RecursionError, OSError):
        body = b"!"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            sock.sendto(body, CHANNEL)
    except OSError:
        pass


class Evidence(NamedTuple):
    model: str
    requests: int


def mounts(folder):
    return [
        "--ro-bind",
        str(folder / "request.json"),
        "/etc/codex/hooks.json",
        "--ro-bind",
        str(Path(__file__).resolve()),
        "/request.py",
        "--ro-bind",
        str(folder / "m"),
        CHANNEL,
    ]


def clean_turn(out, thread):
    """The CLI maps a model reroute to an error item. Reject any ambiguous turn."""
    events = []
    for line in out.splitlines():
        obj = json.loads(line)
        if not isinstance(obj, dict):
            return False
        kind = obj.get("type")
        if kind == "thread.started" and obj.get("thread_id") != thread:
            return False
        if kind in ("item.started", "item.updated", "item.completed"):
            item = obj.get("item")
            if not isinstance(item, dict) or not isinstance(item.get("type"), str):
                return False
            # A local catalog miss can precede the turn. No diagnostic is
            # permitted within the turn, where reroutes are reported.
            if item.get("type") == "error" and (
                events != ["thread.started"]
                or not str(item.get("message", "")).startswith("Model metadata for `")
            ):
                return False
        else:
            events.append(kind)
    return events == ["thread.started", "turn.started", "turn.completed"]


class Observer:
    """Short-lived private datagrams. Only validated aggregate evidence survives."""

    def __init__(self, folder):
        self.folder = folder
        self.frames = []
        self.bad = False
        self.sock = None

    def __enter__(self):
        import asyncio

        from .runtime import bind_address

        self.loop = asyncio.get_running_loop()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self.sock.setblocking(False)
            with bind_address(self.folder / "m") as address:
                self.sock.bind(address)
            hooks = {
                event: [
                    {"hooks": [{"type": "command", "command": COMMAND, "timeout": 2}]}
                ]
                for event in EVENTS
            }
            (self.folder / "request.json").write_text(json.dumps({"hooks": hooks}))
            self.loop.add_reader(self.sock, self.drain)
        except BaseException:
            self.sock.close()
            raise
        return self

    def __exit__(self, *_):
        self.loop.remove_reader(self.sock)
        self.sock.close()
        self.frames.clear()

    def drain(self):
        for _ in range(2 * MAX_CALLS + 1):
            try:
                raw = self.sock.recv(513)
            except BlockingIOError:
                return
            except OSError:
                self.bad = True
                return
            if len(raw) > 512 or len(self.frames) >= 2 * MAX_CALLS:
                self.bad = True
                continue
            self.frames.append(raw)

    def verify(self, out, totals):
        self.drain()
        if self.bad or not self.frames or totals.get("partial"):
            return None
        try:
            snapshots = [json.loads(raw) for raw in self.frames]
            thread, turn, _, model, _ = snapshots[0]
            if not valid_model(model) or not clean_turn(out, thread):
                return None
            ledger = {}
            names = {}
            for tid, turn_id, request, name, values in snapshots:
                if (
                    (tid, turn_id) != (thread, turn)
                    or not valid_model(name)
                    or not all(
                        isinstance(k, str) and ID.fullmatch(k)
                        for k in (tid, turn_id, request)
                    )
                ):
                    return None
                if request not in ledger and values is None:
                    names[request] = name
                    ledger[request] = None
                elif (
                    request in ledger
                    and ledger[request] is None
                    and names[request] == name
                    and isinstance(values, list)
                    and len(values) == 3
                    and counts(dict(zip(FIELDS, values, strict=True)))
                ):
                    ledger[request] = values
                else:
                    return None
            if not all(ledger.values()) or len(ledger) > MAX_CALLS:
                return None
            if tuple(map(sum, zip(*ledger.values(), strict=True))) == counts(totals):
                # Different complete requests may have different client models.
                # Never apportion the turn total between them.
                return Evidence(
                    model if len(set(names.values())) == 1 else "MIXED", len(ledger)
                )
        except (ValueError, TypeError, RecursionError, KeyError):
            return None
        return None


if __name__ == "__main__":
    send()
