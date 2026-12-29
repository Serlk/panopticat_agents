"""Loopback transport doubles. No real credentials, SSH, model or project."""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from worker import adapters, strata, strata_mode, strata_pair
from worker.policy import StrataOptions
from worker.runtime import Failure
from worker.strata_profiles import GLIMMER, QWEN

from .test_strata import DUMMY, answer, tool
from .test_strata_mode import make, status
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def options(*efforts):
    return StrataOptions(
        enabled=True,
        model=GLIMMER,
        glimmer={
            "observed_model": GLIMMER,
            "context": 32768,
            "slots": 1,
            "vision": False,
            "generation": True,
            "object_schema": True,
            "sequential_tools": True,
            "verified_efforts": list(efforts),
        },
    )


def candidate(e, handler, *efforts):
    node = make(e)
    e.cfg.strata = options(*efforts)
    node.status = strata_mode.projected(
        status(model=GLIMMER, profile="glimmer-32.json")
    )
    node.poll = AsyncMock()
    client = strata.Client(
        DUMMY, transport=httpx.MockTransport(handler), options=e.cfg.strata
    )
    client.node = node
    node.adapter.client = client
    return client


def test_owner_only():
    assert StrataOptions().model == QWEN
    for props in [
        {"model": GLIMMER},
        {"model": QWEN, "glimmer": options().glimmer},
        {"model": "glimmer-32"},
        {"verified_efforts": ["high"]},
    ]:
        with pytest.raises(ValueError):
            StrataOptions(**props)
    for wrong in [
        {"observed_model": QWEN},
        {"slots": 2},
        {"vision": True},
        {"context": 65536},
        {"generation": False},
        {"verified_efforts": ["medium"]},
    ]:
        with pytest.raises(ValueError):
            StrataOptions(model=GLIMMER, glimmer=options().glimmer.model_dump() | wrong)
    ollama = adapters.installed()["ollama"]
    assert not ollama.supported and not ollama.capabilities


def test_modes_and_reversal(e):
    client = candidate(e, None)
    node = client.node
    assert not node.admission()
    assert node.projection()["expected_model"] == GLIMMER
    node.status.update(
        auto=True, profile="auto-glimmer-32.json", mode="standby", loaded=False
    )
    assert node.reason() == "AUTO_SLEEP"
    node.status.update(auto=False, profile="glimmer-32.json")
    assert node.reason() == "STANDBY"
    node.status.update(mode="gaming", manual=True)
    assert node.admission() == "GAMING"
    node.status = status()
    assert node.admission() == "PROFILE_UNSUPPORTED"
    e.cfg.strata = StrataOptions(enabled=True)
    assert not node.admission()
    assert node.adapter.probe(e.cfg) == "MODEL_UNAVAILABLE"
    assert e.providers.choose({"provider": "strata", "strata_model": GLIMMER}) == (
        None,
        "profile_changed",
    )


def test_efforts_and_schema():
    c = strata.Client(DUMMY, options=options("low", "high"))
    for effort in ("low", "high"):
        assert (
            strata.build([], meter=c, schema=strata.SCHEMA, effort=effort)[
                "reasoning_effort"
            ]
            == effort
        )
        with pytest.raises(Failure):
            strata.build(
                [],
                meter=strata.Client(DUMMY, options=options()),
                schema=strata.SCHEMA,
                effort=effort,
            )
    assert "reasoning_effort" not in strata.build([], meter=c, tools=True)
    with pytest.raises(Failure):
        strata.build([], meter=c, tools=True, effort="low")
    with pytest.raises(Failure):
        strata.build(
            [],
            meter=c,
            schema={
                "type": "json_schema",
                "json_schema": {"schema": {"type": "array"}},
            },
        )


def preflight(path, model=GLIMMER):
    return {
        "/health": {
            "model": model,
            "max_context": 32768,
            "loaded": True,
            "api_key": True,
            "images": False,
            "status": "ok",
        },
        "/v1/models": {"data": [{"id": model}]},
        "/v1/status": {"model": model, "loaded": True},
        "/metrics": {"live": {"model": model, "queued": 0, "state": "idle"}},
    }[path]


def test_exact_identity(e):
    for wrong in ["/health", "/v1/models", "/v1/status", "/metrics", strata.CHAT, None]:
        asyncio.run(check_identity(e, wrong))


async def check_identity(e, wrong):
    posted = []

    def handler(req):
        path = req.url.path
        model = QWEN if wrong == path else GLIMMER
        if path == strata.CHAT:
            posted.append(json.loads(req.content)["model"])
            return httpx.Response(200, json=answer() | {"model": model})
        return httpx.Response(200, json=preflight(path, model))

    c = candidate(e, handler)

    async def perform():
        await c.inspect()
        return await c.request(strata.CHAT, strata.build([], meter=c))

    if wrong:
        with pytest.raises(Failure, match="model"):
            await perform()
    else:
        assert (await perform())["model"] == GLIMMER
    assert posted == ([GLIMMER] if wrong in (None, strata.CHAT) else [])


@run
async def test_model_drift_during_git(e):
    c = candidate(e, lambda r: pytest.fail("unexpected send"))
    c.guard = lambda: None

    async def change():
        c.node.status["model"] = QWEN

    c.before_send = change
    with pytest.raises(Failure, match="mode_blocked"):
        await c.request(strata.CHAT, strata.build([], meter=c))


@run
async def test_sse_without_reasoning(e):
    def handler(req):
        parts = [
            {
                "model": GLIMMER,
                "choices": [{"delta": {"reasoning_content": "PRIVATE"}}],
            },
            {
                "model": GLIMMER,
                "choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}],
            },
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join("data: " + json.dumps(row) + "\n\n" for row in parts)
            + "data: [DONE]\n\n",
        )

    c = candidate(e, handler)
    assert await c.request(strata.CHAT, strata.build([], meter=c, stream=True)) == "42"


@run
async def test_two_tools_and_telemetry(e):
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        calls = [tool(), tool("two", args='{"path":"test.py"}'), None]
        return httpx.Response(
            200, json=answer(calls[len(bodies) - 1]) | {"model": GLIMMER}
        )

    c = candidate(e, handler, "low_tools")
    samples = []
    chat = strata.MeteredChat(c, samples.append)
    execute = AsyncMock(return_value={"output": "test"})
    _, result, _ = await strata.dialogue(chat, "read", execute, lambda: None, 3)
    assert result["summary"] == "inspected" and execute.await_count == 2
    assert all(
        r["model"] == GLIMMER and r["reasoning_effort"] == "low" for r in bodies[:2]
    )
    assert [
        m["tool_call_id"] for m in bodies[-1]["messages"] if m["role"] == "tool"
    ] == ["one", "two"]
    assert samples[-1]["client_model"] == strata.usage.ClientModel("HTTP", GLIMMER)


@run
async def test_cancel_during_call(e):
    started = asyncio.Event()

    async def handler(req):
        started.set()
        await asyncio.Event().wait()

    c = candidate(e, handler)
    task = asyncio.create_task(c.request(strata.CHAT, strata.build([], meter=c)))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@run
async def test_legacy_pair_blocked_before_replay(e):
    candidate(e, None)
    with pytest.raises(ValueError, match="compact-32"):
        await strata_pair.evaluate(e, None, lambda: None, None)


@run
async def test_profile_reload_before_cached_pair(e):
    def reload():
        e.cfg.strata = options()

    with pytest.raises(ValueError, match="compact-32"):
        await strata_pair.evaluate(e, None, reload, None)


@run
async def test_missing_or_busy_metrics_block_glimmer(e):
    for sample in [
        {},
        None,
        {"state": "idle"},
        {"state": "ready", "queued": True},
        {"state": "unloaded", "queued": 0},
        {"state": "idle", "running": 1, "queued": 0},
    ]:

        def handler(req, value=sample):
            body = (
                {"live": value}
                if req.url.path == "/metrics"
                else preflight(req.url.path)
            )
            return httpx.Response(200, json=body)

        client = candidate(e, handler)
        with pytest.raises(Failure, match="mode_blocked"):
            await client.inspect()


@run
async def test_high_only_for_requested_verified_synthesis(e):
    requests = []

    def handler(req):
        requests.append(json.loads(req.content))
        return httpx.Response(200, json=answer() | {"model": GLIMMER})

    for efforts, deep in [
        (("low", "high"), True),
        (("low",), True),
        (("low", "high"), False),
    ]:
        c = candidate(e, handler, *efforts)
        await strata.dialogue(c, "read", None, lambda: None, 1, deep=deep)
    assert [r["reasoning_effort"] for r in requests] == ["high", "low", "low"]
    assert all(r["max_tokens"] == 4096 for r in requests)


@run
async def test_verified_correction_only_once(e):
    from types import SimpleNamespace
    from unittest.mock import patch

    from worker import memory, rag

    e.cfg.strata = options("low")
    root = SimpleNamespace(root=e.cwd)
    pin = (None, str(e.cwd), None, None, [])
    evidence = [
        {"source": 1, "path": "guide.md", "line": 3, "text": "WAL uses a shared file."}
    ]
    attempts = []
    good = {
        "answer": "WAL uses a shared file.",
        "sources": [{"source": 1, "quote": "WAL uses a shared file."}],
    }

    async def consult(engine, pid, payload, valid, **kw):
        assert valid()
        await kw["verify_revision"]()
        assert "rejected-value" not in str(payload)
        attempts.append(payload)
        return {
            "model": GLIMMER,
            "status": "ok",
            "answer": json.dumps(good) if len(attempts) == 2 else "rejected-value",
        }

    with (
        patch.object(memory, "scope", return_value=(pin, None, "git", None)),
        patch.object(memory, "head", return_value="abc"),
        patch.object(e, "read_project", return_value=root),
        patch.object(rag, "excerpts", return_value=evidence),
        patch.object(rag.answer_evidence, "relevant", return_value=evidence),
        patch.object(rag.supervision, "local_policy", return_value=""),
        patch.object(strata, "consult", side_effect=consult),
    ):
        for expected in ["ANSWER", "INSUFFICIENT"]:
            res = await rag.generate(e, "demo", "WAL", ["match"], pin, "abc", False)
            assert res["status"] == expected
    assert len(attempts) == 4 and len({r["evidence"] for r in attempts}) == 1
