"""Per-attempt model observation. No external API or worker login."""

import asyncio
import json
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import (
    adapters,
    attempt_environment,
    provider_api,
    providers,
    runtime,
    usage,
)
from worker import codex_request as cr

from .test_displacement import cohort, compare
from .test_providers import configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit

MODEL = "gpt-0-fixture"
TOTAL = {"input_tokens": 34, "cached_input_tokens": 4, "output_tokens": 11}
START = {"type": "thread.started", "thread_id": "thread"}
TURN = {"type": "turn.started"}
END = {"type": "turn.completed", "usage": TOTAL}
EVENT = {
    "kind": "sampling",
    "thread_id": "thread",
    "turn_id": "turn",
    "request_id": "r1",
    "attempt_number": 1,
    "model": MODEL,
    "cwd": "private",
    "transcript_path": "private",
    "error": "private",
    "response_id": "private",
}
PRE = EVENT | {"hook_event_name": "PreModelRequest"}
POST = EVENT | {
    "hook_event_name": "PostModelRequest",
    "status": "completed",
    "token_usage": TOTAL,
}


def stream(*items):
    return b"".join(json.dumps(x).encode() + b"\n" for x in items)


def send(folder, data):
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock,
        runtime.bind_address(folder / "m") as address,
    ):
        sock.sendto(data, address)


def test_paired_aggregate_only_and_private_namespaces(tmp_path):
    async def probe():
        other = tmp_path / "other"
        other.mkdir()
        with cr.Observer(tmp_path) as a, cr.Observer(other) as b:
            for event in (
                PRE,
                POST,
                PRE | {"request_id": "r2"},
                POST | {"request_id": "r2"},
            ):
                data = cr.packet(event)
                assert b"private" not in data
                send(tmp_path, data)
            await asyncio.sleep(0.01)
            total = {k: v * 2 for k, v in TOTAL.items()}
            out = stream(START, TURN, END | {"usage": total})
            assert a.verify(out, total) == cr.Evidence(MODEL, 2)
            assert b.verify(out, total) is None
            assert a.verify(out, TOTAL) is None
        assert not a.frames and a.sock.fileno() == -1

    asyncio.run(probe())


@pytest.mark.parametrize(
    "change",
    [
        {"thread_id": "other"},
        {"turn_id": "other"},
        {"request_id": "other"},
        {"agent_id": "other"},
        {"attempt_number": 2},
        {"attempt_number": True},
        {"model": "gpt-0-other"},
        {"kind": "foreground_compaction"},
        {"status": "failed"},
        {"status": "cancelled"},
        {"token_usage": None},
        {"token_usage": TOTAL | {"cached_input_tokens": 50}},
        {"token_usage": TOTAL | {"input_tokens": True}},
        {"token_usage": TOTAL | {"output_tokens": 12}},
    ],
)
def test_bad_delivery_never_attributed(tmp_path, change):
    async def probe():
        with cr.Observer(tmp_path) as observer:
            send(tmp_path, cr.packet(PRE))
            send(tmp_path, cr.packet(POST | change))
            assert observer.verify(stream(START, TURN, END), TOTAL) is None

    asyncio.run(probe())


@pytest.mark.parametrize(
    "name",
    [
        "sk-test-key",
        "../private",
        "gpt-4/a",
        "gpt-4\nprivate",
        "UNKNOWN",
        "gpt-0-" + ("x" * 100),
        None,
        [],
    ],
)
def test_reject_invalid_or_path_like_model(name):
    assert cr.packet(PRE | {"model": name}) == b"!"


def test_mixed_stream_replays_reroutes_and_truncation(tmp_path):
    async def probe():
        with cr.Observer(tmp_path) as obs:
            send(tmp_path, cr.packet(PRE))
            ok = stream(START, TURN, END)
            assert obs.verify(ok, TOTAL) is None
            send(tmp_path, cr.packet(POST))
            assert obs.verify(ok, TOTAL) == cr.Evidence(MODEL, 1)
            assert obs.verify(ok, TOTAL | {"partial": True}) is None
            reroute = {
                "type": "item.completed",
                "item": {"type": "error", "message": "model rerouted: first -> second"},
            }
            for data in (
                stream(START, TURN, reroute, END),
                ok[:-4],
                ok + ok,
                stream(TURN, END),
                stream(START, TURN, {"type": "item.completed", "item": {}}, END),
                stream(START, TURN, {"type": "turn.failed"}),
                stream(START, TURN, {"type": "model.rerouted"}, END),
            ):
                assert obs.verify(data, TOTAL) is None
            send(tmp_path, cr.packet(POST))
            assert obs.verify(ok, TOTAL) is None
            send(tmp_path, b"x" * 600)
            assert obs.verify(ok, TOTAL) is None and obs.bad

    asyncio.run(probe())


def test_no_agent_message_or_configuration_can_forge_observation(e):
    data = {
        "summary": "private",
        "request_model": MODEL,
        "_usage": {"request_evidence": [MODEL, 1]},
    }
    _, result, _ = adapters.codex_result(
        stream(
            START,
            TURN,
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": json.dumps(data)},
            },
            END,
        )
    )
    assert "request_evidence" not in result["_usage"]
    result["_usage"]["request_evidence"] = [MODEL, 1]
    t = {
        "attempts": [{"provider": "codex", "assigned_model": "UNKNOWN"}],
        "task_id": "a" * 32,
        "project": "demo",
    }
    usage.record(e, t, result)
    assert "request_model" not in t["attempts"][0]
    assert usage.measurement(t["attempts"][0]) == (45, True)
    assert not e.cfg.codex_request_metrics


def test_only_separate_carrier_gets_hook_and_environment_key(e, tmp_path):
    cfg = e.cfg
    cfg._tools = []
    agent = adapters.Codex("codex", "Codex")
    t = {"owner": "codex"}
    sock = tmp_path / "socket"
    with patch.object(
        adapters, "codex_programs", return_value=(Path("/codex"), Path("/helper"))
    ):
        off = adapters.codex_carrier(cfg, sock)
        assert cr.CHANNEL not in off
        initial = attempt_environment.capture(t, cfg, agent)
        with pytest.raises(ValueError):
            adapters.codex_carrier(cfg, sock, observer=True)
        cfg.codex_request_metrics = True
        args = adapters.codex_carrier(cfg, sock, observer=True)
        assert initial != attempt_environment.capture(t, cfg, agent)
        assert cr.CHANNEL in args and "/etc/codex/hooks.json" in args
        for dst in (cr.CHANNEL, "/etc/codex/hooks.json", "/request.py"):
            assert args[args.index(dst) - 2] == "--ro-bind"
        assert "--ignore-user-config" in args
        assert not any("bypass" in s for s in args)
        assert args[args.index("--remount-ro") :] == off[off.index("--remount-ro") :]
        assert cr.CHANNEL not in runtime.base(cfg)
        assert "/request.py" not in runtime.base(cfg)


def test_separate_provenance_unknown_attempt_blocks_comparison():
    jobs = cohort()
    for t in jobs[:3]:
        t["attempts"][0].update(
            assigned_model="UNKNOWN",
            model="UNKNOWN",
            request_model=MODEL,
            request_count=1,
        )
    row = compare(jobs)
    assert (
        row["matched"] == 3 and row["requested_codex"] == 3 and not row["unknown_codex"]
    )
    a = jobs[0]["attempts"][0]
    a["request_model"] = "gpt-0-other"
    assert compare(jobs)["matched"] == 0
    a["request_model"] = MODEL
    a.update(model=MODEL, assigned_model=MODEL)
    assert compare(jobs)["matched"] == 0
    a.update(model="UNKNOWN", assigned_model="UNKNOWN", failed=True)
    assert compare(jobs)["matched"] == 0


def offline(cfg, sock, *, observer=False, reroute=False):
    """No login file, home, workspace socket, tools, network or external model."""
    binary, helper = adapters.codex_programs()
    args = runtime.base(cfg, True) + [
        "--dir",
        "/tmp/codex",
        "--setenv",
        "CODEX_HOME",
        "/tmp/codex",
    ]
    for path in (binary, helper):
        args += ["--ro-bind", str(path), str(path)]
    if reroute:
        args += ["--setenv", "TEST_REROUTE", "1"]
    if observer:
        args += cr.mounts(sock.parent)
    args += [
        "--ro-bind",
        str(Path(__file__).with_name("codex_request_pilot.py")),
        "/pilot.py",
        "--remount-ro",
        "/",
        "/usr/bin/python3",
        "-I",
        "-B",
        "/pilot.py",
        str(binary),
        "--no-daemon",
        "-a",
        "never",
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--json",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
    ]
    for name in (
        "apps",
        "plugins",
        "shell_tool",
        "unified_exec",
        "multi_agent",
        "multi_agent_v2",
        "shell_snapshot",
        "unbounded_connection_retries",
    ):
        args += ["--disable", name]
    assert (
        "--share-net" not in args
        and "--unshare-all" in args
        and not any("auth.json" in x for x in args)
    )
    return args


@run
async def test_real_cli_in_offline_namespace(e):
    if not adapters.CODEX.is_file():
        pytest.skip("local Codex CLI unavailable")
    agent = adapters.Codex("codex", "Codex")
    configure(e, agent)
    e.cfg.local_order = False
    with (
        patch.object(agent, "probe", return_value="CONFIGURED"),
        patch.object(adapters, "codex_carrier", side_effect=offline) as carrier,
    ):
        from functools import partial

        for enabled, reroute in ((False, False), (True, False), (True, True)):
            carrier.side_effect = partial(offline, reroute=reroute)
            e.cfg.codex_request_metrics = enabled
            task = await submit(e, provider="codex", kind="analyze", paths=["app.py"])
            assert task["status"] == "COMPLETED", task.get("reason")
            [a] = task["attempts"]
            assert usage.measurement(a) == (45, True)
            assert a["model"] == a["assigned_model"] == "UNKNOWN"
            assert usage.requested_model(a) == (
                MODEL if enabled and not reroute else None
            )
            assert "request_model" not in json.dumps(providers.checkpoint(task))
            assert "request_model" not in json.dumps(provider_api.snapshot(e))
    rows = usage.breakdown(e)
    assert len(rows) == 2 and sum(x["input_tokens"] for x in rows) == 102
    assert {x["model"] for x in rows if x.get("model_source") == "request"} == {MODEL}


@pytest.mark.parametrize("variant", ["matched", "different", "failure", "unobserved"])
def test_rag_keeps_unknown_initial_assignment_and_failed_cost(e, variant):
    from worker import lab_metrics

    from .test_lab_metrics import put, rag_costs, rag_sample

    jobs = rag_sample(e)
    if variant != "failure":
        jobs.pop()
    for t in jobs:
        [a] = t["attempts"]
        a.update(
            assigned_model="UNKNOWN",
            model="UNKNOWN",
            request_model=MODEL,
            request_count=1,
        )
    if variant == "different":
        jobs[3]["attempts"][0]["request_model"] = "gpt-0-other"
    if variant == "unobserved":
        jobs[-1]["attempts"][0].pop("request_model")
    put(e, *jobs)
    projection = rag_costs(e)
    if variant == "matched":
        assert projection["pairs"][0]["components"] == [
            {
                "provider": "codex",
                "model": "request:" + MODEL,
                "enabled": 180,
                "disabled": 300,
            }
        ]
        assert lab_metrics.cohorts(e, "demo")[0]["model"] == "request:" + MODEL
        assert usage.rag_report(e, jobs)[0]["matched"] == 3
    else:
        assert not projection["pairs"] and projection["gaps"]["unknown_model"] == 1
    assert sum(r["known_tokens"] for r in lab_metrics.cohorts(e, "demo")) == (
        660 if variant == "failure" else 480
    )
    assert all(t["attempts"][0]["assigned_model"] == "UNKNOWN" for t in jobs)


def test_collector_drops_invalid_and_excess_datagrams(tmp_path):
    async def probe():
        with cr.Observer(tmp_path) as obs:
            for _ in range(cr.MAX_CALLS + 1):
                send(tmp_path, cr.packet(PRE))
                send(tmp_path, cr.packet(POST))
                obs.drain()
            assert obs.bad and len(obs.frames) == cr.MAX_CALLS * 2
            assert obs.verify(stream(START, TURN, END), TOTAL) is None

    asyncio.run(probe())


@run
async def test_missing_optional_observer_runs_once(e):
    e.cfg.codex_request_metrics = True
    out = stream(
        START,
        TURN,
        {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}},
        END,
    )
    with (
        patch.object(cr.Observer, "__enter__", side_effect=OSError),
        patch.object(adapters, "codex_carrier", return_value=[]) as carrier,
        patch.object(runtime, "run", return_value=(0, out, b"")) as runner,
    ):
        _, result, _ = await runtime.invoke(
            e.cfg, e.root, "synthetic", None, None, provider="codex"
        )
    runner.assert_awaited_once()
    carrier.assert_called_once()
    assert not carrier.call_args.kwargs.get("observer")
    assert result["_usage"]["input_tokens"] == 34
    assert "request_evidence" not in result["_usage"]
