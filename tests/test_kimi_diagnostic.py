"""Offline invocation and recovery tests. No CLI, user credentials or external agents."""

import asyncio
import json
from unittest.mock import patch

import pytest

from worker import center, delivery, kimi_diagnostic, providers, runtime, server
from worker.engine import Engine, compact

from .test_delivery_replay import history
from .test_monitor_history import paired
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run, submit


@pytest.mark.parametrize(
    "line",
    [
        '\x1b[31m{"message":"401 unauthorized"}',
        "failure\nRetry-After: invalid 401",
        "[tool] quota exceeded\nRetry-After: 30",
        "untrusted\r401",
        '{"type":"error","message":"429"}',
        "Retry-After: 401",
    ],
)
def test_untrusted_terminal_does_not_confirm_refusal(line):
    assert runtime.classify(line).reason == "cli"


def test_delay_is_not_an_http_code():
    assert runtime.classify("429\r\nRetry-After: 401\r\n").reason == "rate_limit"
    assert runtime.classify("unknown\nRetry-After: 429").reason == "cli"
    delayed = runtime.classify("429\r\nRetry-After:\t30\t")
    assert delayed.reason == "rate_limit" and delayed.until
    assert kimi_diagnostic.terminal(b"ECONNRESET\r\nRetry-After:\t30\t") == "ECONNRESET"


@pytest.mark.parametrize(
    ("code", "out", "err", "reason", "expected"),
    [
        (1, b"", b"", "cli", "UNKNOWN"),
        (7, b"", b"bwrap: creating namespace failed", "cli", "SANDBOX"),
        (17, b"", b"certificate verify failed", "cli", "TLS"),
        (1, b"", b"error: ENOTFOUND fixture", "network", "DNS"),
        (1, b"", b"error: connection refused", "cli", "CONNECT"),
        (1, b"", b"no space left on device", "cli", "RESOURCE"),
        (2, b"", b"error: unknown option", "cli", "CONFIG"),
        (1, b'{"type":"error","code":"SESSION_OCCUPIED"}', b"", "cli", "SESSION"),
        (
            0,
            b'{"role":"assistant","content":"ok"}\n{"type":"error","message":"ETIMEDOUT"}',
            b"",
            "cli",
            "TIMEOUT",
        ),
        (
            0,
            b'{"role":"assistant","content":[{"text":123}]}',
            b"",
            "invalid_reply",
            "UNKNOWN",
        ),
        (1, b'{"role":"assistant","content":"429 ECONNRESET"}', b"", "cli", "UNKNOWN"),
        (1, b'{"type":"error","message":"quota exhausted"}', b"", "cli", "UNKNOWN"),
        (1, b"", b'{"message":"quota exceeded","type":"error"}', "cli", "UNKNOWN"),
        (1, b"", b"failure\n" + b"a" * 8193 + b" ECONNRESET", "cli", "UNKNOWN"),
    ],
)
def test_invocation(e, code, out, err, reason, expected):
    with (
        patch.object(runtime, "carrier", return_value=[]),
        patch.object(runtime, "run", return_value=(code, out, err)),
        pytest.raises(runtime.Failure) as failure,
    ):
        asyncio.run(runtime.invoke(e.cfg, e.root, "fixture", None, None))
    assert failure.value.reason == reason
    assert failure.value.diagnostic == {
        "stage": "EXIT" if code else "PARSE",
        "code": code,
        "stdout": bool(out),
        "stderr": bool(err),
        "hint": expected,
        "bridge": False,
    }


@run
async def test_ledger_history_control_and_no_replay(e):
    e.register(e.cwd, "demo")
    a, b = Fake("kimi", runtime.invoke), Fake("codex")
    configure(e, a, b)
    out = b'{"type":"error","message":"ETIMEDOUT private-sentinel"}'
    err = b"private-sentinel"
    with (
        patch.object(runtime, "carrier", return_value=[]),
        patch.object(runtime, "run", return_value=(17, out, err)),
    ):
        task = await submit(e, provider="kimi", kind="research")
    key = task["task_id"]
    assert task["status"] == providers.WAIT and task["reason"] == "cli"
    expected = kimi_diagnostic.observe(17, out, err, False)
    assert expected["hint"] == "TIMEOUT"
    assert "private-sentinel" not in json.dumps(task)
    assert "private-sentinel" not in str(
        e.db.execute("SELECT group_concat(sanitized_payload) FROM events").fetchone()[0]
    )
    assert "kimi_diagnostic" not in json.dumps(providers.checkpoint(task))
    assert [
        row["kimi_diagnostic"] for row in history(e) if "kimi_diagnostic" in row
    ] == [expected]
    for name in ("kimi_status", "agent_providers"):
        report = (await server.build(e).call_tool(name, {"task_id": key}))[1]
        assert report["kimi_diagnostic"] == expected
        assert report["replay_blocked"] and report["delivery"] == "UNKNOWN"
    again = Engine(e.cfg, e.cwd)
    try:
        configure(again, a, b)
        again.db.execute("UPDATE breaker SET state='CLOSED',reason='',next=0")
        await again.recover()
        again.providers.tick()
        async with paired(again, center.app_for(again), "control") as c:
            for endpoint, field in (("providers", "jobs"), ("monitor", "tasks")):
                data = (await c.get("/api/" + endpoint)).json()
                row = next(x for x in data[field] if x["task_id"] == key)
                assert (
                    row["attempts"][0]["kimi_diagnostic"]
                    == row["kimi_diagnostic"]
                    == expected
                )
                assert row["replay_blocked"] and "private-sentinel" not in json.dumps(
                    data
                )
            assert (
                await c.post("/api/control", json={"action": "retry", "id": key})
            ).status_code == 409
        assert len(a.calls) == 1 and not b.calls and not again.live
    finally:
        await again.close()
        again.db.close()


def test_invalid_or_unrelated_observations_are_omitted():
    detail = kimi_diagnostic.observe(17, b"a", b"", False)
    for extra in (
        {"code": True},
        {"code": -1},
        {"code": 256},
        {"hint": []},
        {"hint": "private-sentinel"},
        {"raw": "private-sentinel"},
        {"stdout": 1},
        {"stage": "PARSE"},
    ):
        attempt = {
            "provider": "kimi",
            "failed": True,
            "kimi_diagnostic": detail | extra,
        }
        assert "kimi_diagnostic" not in delivery.history(attempt)
        assert "kimi_diagnostic" not in compact({"attempts": [attempt]})
    assert not kimi_diagnostic.fields(
        {"provider": "codex", "failed": True, "kimi_diagnostic": detail}
    )


@run
async def test_bridge_records_only_arrival_of_a_valid_request(e):
    async def execute(obj):
        return {"text": "fixture"}

    async def transport(cfg, sock, *args, **kwargs):
        with runtime.bind_address(sock) as address:
            reader, writer = await asyncio.open_unix_connection(address)
        writer.write(b'{"tool":"read_file","path":"app.py"}\n')
        await writer.drain()
        assert "text" in json.loads(await reader.readline())
        writer.close()
        await writer.wait_closed()
        return 2, b"", b"error"

    e.cfg._static_read = True
    with (
        patch.object(
            runtime, "carrier", side_effect=lambda cfg, folder, sock, sid: sock
        ),
        patch.object(runtime, "run", side_effect=transport),
        pytest.raises(runtime.Failure) as failure,
    ):
        await runtime.invoke(e.cfg, e.root, "fixture", None, execute)
    assert failure.value.diagnostic["bridge"] is True


@run
async def test_real_refusal_keeps_diagnostic_out_of_next_provider_prompt(e):
    e.register(e.cwd, "demo")
    a, b = Fake("kimi", runtime.invoke), Fake("codex")
    configure(e, a, b)
    with (
        patch.object(runtime, "carrier", return_value=[]),
        patch.object(runtime, "run", return_value=(1, b"", b"quota exhausted")),
    ):
        t = await submit(e, provider="kimi", kind="research")
    assert len(a.calls) == len(b.calls) == 1
    assert t["status"] == "COMPLETED" and t["owner"] == "codex"
    assert (
        "kimi_diagnostic" not in compact(t) and "kimi_diagnostic" not in b.calls[0][0]
    )
    rows = [row for row in history(e) if "kimi_diagnostic" in row]
    assert (
        len(rows) == 1 and rows[0]["attempt"] == 1 and rows[0]["delivery"] == "REFUSED"
    )
    assert not any("kimi_diagnostic" in str(row) for row in e.events())
    e.db.execute(
        """UPDATE events SET sanitized_payload=json_set(sanitized_payload,
                 '$.replay.kimi_diagnostic.code', 42) WHERE event_id=?""",
        (rows[0]["id"],),
    )
    assert all("kimi_diagnostic" not in row for row in history(e))


@pytest.mark.parametrize(
    "out",
    [
        b'{"role":"assistant","content":[{"text":123}]}',
        b'{"type":"session.resume_hint","session_id":123}\n{"role":"assistant","content":"ready"}',
        b'{"type":"error","message":"quota exceeded"}',
    ],
)
def test_bad_stream_cannot_allow_second_execution(e, out):
    async def check():
        e.register(e.cwd, "demo")
        a, b = Fake("kimi", runtime.invoke), Fake("codex")
        configure(e, a, b)
        with (
            patch.object(runtime, "carrier", return_value=[]),
            patch.object(runtime, "run", return_value=(0, out, b"")),
        ):
            t = await submit(e, provider="kimi", kind="research")
        assert compact(t)["delivery"] == "UNKNOWN" and delivery.ambiguous(t)
        assert not b.calls and len(a.calls) == 1
        again = Engine(e.cfg, e.cwd)
        try:
            configure(again, a, b)
            again.db.execute("UPDATE breaker SET state='CLOSED',reason='',next=0")
            await again.recover()
            again.providers.tick()
            assert not b.calls and not again.live
            key = t["task_id"]
            assert compact(again.task(key))["replay_blocked"]
            with pytest.raises(ValueError):
                center.perform(again, center.Action(action="retry", id=key))
            with pytest.raises(ValueError):
                await again.takeover(key)
        finally:
            await again.close()
            again.db.close()

    asyncio.run(check())


@run
async def test_truncated_invocation_blocks_retry_without_fabricating_exit(e):
    a, b = Fake("kimi", "output_limit"), Fake("codex")
    configure(e, a, b)
    t = await submit(e, provider="kimi", kind="research")
    assert len(a.calls) == 1 and not b.calls
    assert compact(t)["delivery"] == "UNKNOWN" and delivery.ambiguous(t)
    assert "kimi_diagnostic" not in compact(t)


@host
@run
async def test_real_sandbox_process_with_synthetic_failure(e):
    # Only the binary and the managed profile are replaced. Exercise real
    # systemd-run, bwrap, stdin, the workspace socket and both output pipes.
    def carrier(cfg, folder, sock, sid):
        return runtime.base(cfg, carrier=True) + [
            "--ro-bind",
            str(sock),
            "/run/workspace.sock",
            "--remount-ro",
            "/",
            "/usr/bin/python3",
            "-I",
            "-S",
            "-B",
            "-c",
            """
import json,socket,sys
from pathlib import Path
assert sys.stdin.read()=='fixture' and not Path('/profile').exists()
with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(3)
    s.connect('/run/workspace.sock')
    s.sendall(json.dumps({"tool":"read_file","path":"app.py"}).encode()+bytes([10]))
    assert json.loads(s.recv(512))=={"text":"fixture"}
print(json.dumps({"type":"error","message":"EAI_AGAIN private-sentinel"}))
print("private-sentinel",file=sys.stderr)
sys.exit(17)
""",
        ]

    async def execute(obj):
        assert obj == {"tool": "read_file", "path": "app.py"}
        return {"text": "fixture"}

    e.cfg._static_read = True
    with (
        patch.object(runtime, "carrier", carrier),
        pytest.raises(runtime.Failure, match="cli") as error,
    ):
        await runtime.invoke(e.cfg, e.root, "fixture", None, execute)
    assert error.value.diagnostic == {
        "stage": "EXIT",
        "code": 17,
        "stdout": True,
        "stderr": True,
        "bridge": True,
        "hint": "DNS",
    }
