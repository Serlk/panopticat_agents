"""Simulated P100, fake SSH bridge and local subprocesses only. Never load a model."""

import json
import threading
from unittest.mock import patch

import pytest

import p100_guard as guard
from worker import p100, provider_api

from .test_system import e as e  # noqa: PLC0414
from .test_system import run

REQ = {
    "action": "extract",
    "lines": ["fixture: success", "fixture: failed"],
    "question": "Which failed?",
}
ANSWER = {
    "model": guard.MODEL,
    "done": True,
    "done_reason": "stop",
    "response": '{"label":"error","indices":[2]}',
    "thinking": "private reasoning",
    "prompt_eval_count": 73,
    "eval_count": 11,
}


def test_model_input_and_no_invented_lines():
    data = guard.payload(REQ)
    assert data["options"] == {"num_ctx": 4096, "num_predict": 128, "temperature": 0}
    assert (
        data["think"] == "low"
        and not data["stream"]
        and data["keep_alive"] == 0
        and "tools" not in data
    )
    for bad in ([0], [3], [True], [1, 1], []):
        with pytest.raises(guard.Halt):
            guard.extract(
                ANSWER | {"response": json.dumps({"indices": bad, "label": "error"})}, 2
            )
    for bad in ({"done_reason": "length"}, {"model": "other"}):
        with pytest.raises(guard.Halt):
            guard.extract(ANSWER | bad, 2)
    assert "thinking" not in guard.extract(ANSWER, 2)
    for text in ("password=supersecret", "a" * 301, "\n"):
        with pytest.raises(ValueError):
            p100.Brief(**(REQ | {"lines": [text]})).wire()


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Tesla P100, 74, 125, 125, Not Active, Not Active, 0, 0", "thermal_stop"),
        ("Tesla P100, 69, 125, 250, Not Active, Not Active, 0, 0", "power"),
        ("Tesla P100, 60, 125, 125, Active, Not Active, 0, 0", "hardware"),
        ("GPU, 30, 125, 125, Not Active, Not Active, 0, 0", "telemetry"),
        ("", "telemetry"),
    ],
)
def test_bad_sensor_latches_across_restart(tmp_path, line, expected):
    root = tmp_path / "gate"
    with patch.object(guard, "command", return_value=line.encode()):
        assert guard.run(REQ, root)["status"] == expected
    with patch.object(guard, "sample", return_value=50):
        assert guard.run(REQ, root)["status"] == "locked"


def test_minimum_pause_and_hysteresis():
    assert guard.admission({"until": 112}, 59, 111.999) == "cooldown"
    assert guard.admission({"until": 112}, 60, 112) == "ready"
    assert guard.admission({}, 70, 150) == "cooling"
    assert guard.admission({"cooling": True}, 61, 150) == "cooling"
    assert guard.admission({"cooling": True}, 60, 150) == "ready"


@pytest.mark.parametrize(
    "failure,status",
    [
        (guard.Halt("thermal_stop"), "thermal_stop"),
        (OSError(), "telemetry"),
        (70, "cooling"),
    ],
)
def test_inflight_shutdown(tmp_path, failure, status):
    root = tmp_path / "gate"
    stopped = threading.Event()
    started = threading.Event()

    def work(body):
        started.set()
        stopped.wait(2)
        return ANSWER

    with (
        patch.object(guard, "empty", return_value=True),
        patch.object(guard, "sample", side_effect=[58, 59, failure, 60]),
        patch.object(guard.Runner, "serve", side_effect=work),
        patch.object(guard.Runner, "stop", side_effect=stopped.set),
    ):
        assert guard.run(REQ, root) == {
            "status": status,
            **({"temperature": 70} if failure == 70 else {}),
        }
    assert started.is_set() and stopped.is_set()
    with patch.object(guard, "sample", return_value=61):
        assert guard.run(REQ, root)["status"] == (
            "cooling" if failure == 70 else "locked"
        )


def test_exclusive_and_cooldown(tmp_path):
    root = tmp_path / "gate"

    def work(body):
        assert guard.run(REQ, root) == {"status": "busy"}
        return ANSWER

    with (
        patch.object(guard, "empty", return_value=True),
        patch.object(guard, "sample", return_value=58),
        patch.object(guard.Runner, "serve", side_effect=work),
        patch.object(guard.Runner, "stop"),
    ):
        res = guard.run(REQ, root)
        assert res["status"] == "ok" and res["indices"] == [2]
        assert guard.run(REQ, root)["status"] == "cooldown"


@run
async def test_manual_provider_no_project_leak(e):
    e.register(e.cwd, "demo")
    a = e.providers.adapters["p100"]
    assert a.roles == [] and not e.providers.options("p100")["enabled"]
    assert e.providers.choose({"provider": "p100"}) == (None, "capability")
    request = p100.Brief(**REQ)
    helper = e.root / "guard-fixture"
    helper.write_text("""#!/usr/bin/python3 -I
import json,sys
d=json.loads(sys.stdin.readline())
if d["action"]=="status":print('{"status":"ready","temperature":59}')
else:print('{"status":"ok","label":"error","indices":[2],"temperature":63,"eval_count":11,"thinking":"private reasoning"}')
""")
    helper.chmod(0o700)
    with patch.object(p100, "BRIDGE", helper):
        with pytest.raises(ValueError):
            await provider_api.perform(
                e, provider_api.Action(action="enable", provider="p100")
            )
        assert await a.status() == "READY"
        await provider_api.perform(
            e, provider_api.Action(action="enable", provider="p100")
        )
        with pytest.raises(ValueError):
            await p100.consult(e, request)
        e.cfg.allowed_projects["demo"].providers = ["codex", "p100"]
        res = await p100.consult(e, request)
        assert res["indices"] == [2] and not res["verified"]
        assert not e.all() and "thinking" not in res
        from worker import usage

        (row,) = usage.breakdown(e)
        assert row["model"] == guard.MODEL and row["output_tokens"] == 11
        assert all(
            t not in json.dumps(e.events())
            for t in ("fixture: failed", "Which failed", "private reasoning")
        )
        with pytest.raises(ValueError):
            await provider_api.perform(
                e, provider_api.Action(action="limit", provider="p100", value=2)
            )
        e.providers.save("provider/p100", paused=True)
        with pytest.raises(ValueError):
            await p100.consult(e, request)
        helper.chmod(0o755)
        assert not p100.installed()


@run
async def test_disallow_grant_change(e):
    e.register(e.cwd, "demo")
    e.cfg.allowed_projects["demo"].providers = ["p100", "codex"]
    e.providers.save("provider/p100", enabled=True)

    async def cancel(data, check):
        e.cfg.allowed_projects["demo"].providers.remove("p100")
        check()
        raise AssertionError

    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", cancel),
    ):
        assert (await p100.consult(e, p100.Brief(**REQ)))["status"] == "unconfirmed"


def test_last_sample_overheat_latches(tmp_path):
    root = tmp_path / "private"
    with (
        patch.object(guard, "empty", return_value=True),
        patch.object(guard.Runner, "serve", return_value=ANSWER),
        patch.object(guard.Runner, "stop"),
        patch.object(guard, "sample", side_effect=[55, 70, guard.Halt("thermal_stop")]),
    ):
        assert guard.run(REQ, root)["status"] == "thermal_stop"
        assert json.loads((root / "gate.json").read_text())["blocked"]


def test_launch_cannot_outlive_cleanup(tmp_path):
    runner = guard.Runner(tmp_path)
    start = threading.Event()
    events = []

    def launch():
        start.set()
        assert runner.cancelled.wait(1)
        events.append("launch")

    def command(*args, **kwargs):
        events.append(args[1])
        return b""

    def do_work():
        with pytest.raises(guard.Halt):
            runner.serve({})

    with (
        patch.object(runner, "start", side_effect=launch),
        patch.object(guard, "command", side_effect=command),
        patch.object(guard, "empty", return_value=True),
    ):
        child = threading.Thread(target=do_work)
        child.start()
        assert start.wait(2)
        runner.stop()
        child.join(2)
        assert events == ["launch", "kill", "ps"] and not runner.pulse.exists()
        with pytest.raises(guard.Halt):
            runner.serve({})
        assert len(events) == 3


def test_lease_disconnect_terminates_running_worker(tmp_path):
    import os

    read, write = os.pipe()
    lease = guard.Lease(read)
    stopped = threading.Event()

    def work(body):
        os.close(write)
        assert stopped.wait(2)
        return ANSWER

    try:
        with (
            patch.object(guard, "sample", return_value=56),
            patch.object(guard, "empty", return_value=True),
            patch.object(guard.Runner, "serve", side_effect=work),
            patch.object(guard.Runner, "stop", side_effect=stopped.set),
        ):
            assert guard.run(REQ, tmp_path / "gate", lease)["status"] == "disconnected"
            assert stopped.is_set()
    finally:
        os.close(read)


@run
async def test_live_revocation_with_real_bridge(e):
    helper = e.root / "heartbeat"
    helper.write_text("""#!/usr/bin/python3 -I
import sys
sys.stdin.readline()
sys.stdin.buffer.read(1)
""")
    helper.chmod(0o700)
    calls = []

    def check():
        if calls:
            raise ValueError("revoked")
        calls.append(True)

    with (
        patch.object(p100, "BRIDGE", helper),
        pytest.raises(ValueError, match="revoked"),
    ):
        await p100.exchange(b"{}", check)


@run
async def test_mcp_list_and_disconnect(e):
    import asyncio

    from worker import ipc, server

    e.register(e.cwd, "demo")
    m = server.build(e)
    assert "p100_brief" in {t.name for t in await m.list_tools()}
    reader = asyncio.StreamReader()
    finished = asyncio.Event()

    async def stalled(*args):
        try:
            reader.feed_eof()
            await asyncio.Event().wait()
        finally:
            finished.set()

    with (
        patch.object(m, "call_tool", side_effect=stalled),
        pytest.raises(ConnectionError),
    ):
        await ipc.connected_search(m, {}, reader, "p100_brief")
    assert finished.is_set()


def test_runtime_evidence_is_bound_to_launch_and_not_lines(tmp_path):
    runner = guard.Runner(tmp_path)
    one = guard.payload(REQ)
    other = guard.payload(REQ | {"question": "Different question", "lines": ["single"]})

    def observed(body, device=b"Tesla P100-PCIE-16GB, 555.12.34"):
        with patch.object(guard, "command", return_value=device):
            return runner.runtime_id(body)

    base = observed(one)
    assert base and base.startswith("p100-v1:") and base == observed(other)
    assert base != observed(one, b"Tesla P100-PCIE-16GB, 555.12.35")
    assert base != observed(one | {"think": "high"})
    assert one["format"]["properties"]["indices"]["items"]["maximum"] == 2
    altered = guard.payload(REQ)
    altered["format"]["properties"]["indices"]["maxItems"] = 3
    assert base != observed(altered)
    assert base != observed(one | {"options": one["options"] | {"num_ctx": 2048}})
    for attr in ("IMAGE", "WEIGHTS", "WATCH"):
        with patch.object(guard, attr, "changed"):
            assert base != observed(one)
    for malformed in (b"unknown", b"Tesla P100, x", b"Tesla A100, 555.1", b"\xff"):
        assert not observed(one, malformed)
    with patch.object(guard, "command", side_effect=OSError):
        assert runner.runtime_id(one) is None
    with patch.object(guard, "command") as command:
        runner.start()
        command.assert_called_once_with(
            *runner.launch_args(runner.name, tmp_path), timeout=12
        )
        args = command.call_args.args
        assert args[args.index("--network") + 1] == "none"
        assert args[args.index("--pull") + 1] == "never"
        assert "--read-only" in args and guard.IMAGE in args


@pytest.mark.parametrize(
    "tags", ["verified", "wrong_digest", "wrong_format", "ambiguous", "missing_driver"]
)
def test_operator_receipt_after_verified_execution_only(tmp_path, tags):
    model = {
        "model": guard.MODEL,
        "digest": guard.WEIGHTS,
        "details": {"quantization_level": "MXFP4"},
    }
    if tags == "wrong_digest":
        model["digest"] = "invalid"
    if tags == "wrong_format":
        model["details"] = {}
    reply = {"models": [model] * (2 if tags == "ambiguous" else 1)}
    claimed = "p100-v1:" + "f" * 64
    calls = []

    def request(method, body=None):
        calls.append(method)
        return reply if method == "tags" else ANSWER | {"runtime": claimed}

    with (
        patch.object(guard, "sample", return_value=58),
        patch.object(guard, "empty", return_value=True),
        patch.object(guard.Runner, "start"),
        patch.object(guard.Runner, "http", side_effect=request),
        patch.object(guard.Runner, "stop"),
        patch.object(
            guard,
            "command",
            return_value=b"" if tags == "missing_driver" else b"Tesla P100, 555.12",
        ),
    ):
        result = guard.run(REQ, tmp_path / "gate")
    assert claimed not in json.dumps(result) and "thinking" not in result
    assert len(json.dumps(result).encode()) <= 2048
    if tags in ("verified", "missing_driver"):
        assert calls == ["tags", "generate"] and result["status"] == "ok"
        assert ("runtime" in result) == (tags == "verified")
        assert "runtime" not in p100.parse(result, 2)
    else:
        assert (
            calls == ["tags"] and result["status"] != "ok" and "runtime" not in result
        )
