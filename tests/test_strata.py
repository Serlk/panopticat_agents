import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from worker import board, center, provider_api, strata
from worker.policy import StrataOptions
from worker.runtime import Failure

from .test_providers import Fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, job, run, submit

DUMMY = "not-a-real-credential"


def grant(e):
    e.cfg.strata.enabled = True
    e.cfg.allowed_projects["demo"].strata_readonly = True
    a = e.providers.adapters["strata"]
    a.checked = time.monotonic()
    a.health = "CONFIGURED"
    return a


def tool(ident="one", name="read_file", args='{"path":"app.py"}'):
    return {
        "id": ident,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def answer(call=None):
    return {
        "choices": [
            {
                "finish_reason": "stop" if not call else "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": '{"summary":"inspected"}' if not call else None,
                    "tool_calls": [call] if call else [],
                },
            }
        ]
    }


def test_restricted_tools(e):
    assert not e.cfg.strata.enabled and not e.providers.strata_allowed("demo")
    with pytest.raises(ValueError):
        StrataOptions(base_url="http://example.test")
    with pytest.raises(ValueError):
        StrataOptions(model="unregistered")
    for x in [
        tool(name="exec"),
        tool(args='{"path":"/etc/passwd"}'),
        tool(args='{"path":"../x"}'),
        tool(args='{"path":".env"}'),
        tool(args='{"path":"x","extra":1}'),
        tool(args='{"path":"x","path":"y"}'),
        tool(args="null"),
        tool(ident=""),
    ]:
        with pytest.raises(Failure):
            strata.action(x, set())
    seen = set()
    strata.action(tool(), seen)
    for x in (tool(ident="again"), tool(args='{"path":"other"}')):
        with pytest.raises(Failure):
            strata.action(x, seen)
    with pytest.raises(Failure, match="context"):
        strata.build([{"role": "user", "content": "💡" * 7100}], tools=True)
    with pytest.raises(Failure):
        strata.build([], stream=True, tools=True)


@pytest.mark.parametrize(
    ("code", "tries"), [(400, 1), (401, 1), (302, 1), (429, 2), (503, 2)]
)
def test_retry(code, tries):
    calls = []

    def handler(req):
        calls.append(req.url.path)
        assert (
            req.url.host == "127.0.0.1"
            and req.headers.get("authorization") == "Bearer " + DUMMY
        )
        return httpx.Response(
            code, headers={"Retry-After": "0", "Location": "https://invalid.example/"}
        )

    c = strata.Client(DUMMY, transport=httpx.MockTransport(handler))
    with pytest.raises(Failure) as err:
        asyncio.run(c.request(strata.CHAT, {}))
    assert len(calls) == tries and DUMMY not in str(err.value)
    calls.clear()
    with pytest.raises(Failure):
        asyncio.run(c.request(strata.CHAT, {}, effects=True))
    assert len(calls) == 1


@run
async def test_transport_edges(e):
    calls = []

    def fail(req):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("simulated")
        if len(calls) == 2:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"abc"}}]}\n\n',
            )
        return httpx.Response(200, json={"error": DUMMY})

    c = strata.Client(DUMMY, transport=httpx.MockTransport(fail))
    for streaming in (False, True, False):
        with pytest.raises(Failure) as err:
            await c.request(strata.CHAT, {"stream": streaming})
        assert DUMMY not in str(err.value)
    with pytest.raises(Failure):
        await c.request("/v1/unload")
    assert len(calls) == 3


@run
async def test_policy_single_slot_and_fallback(e):
    opts = {"provider": "strata", "role": "researcher", "kind": "research"}
    with pytest.raises(ValueError):
        e.submit(job(**opts))
    a = grant(e)
    with pytest.raises(ValueError):
        e.submit(job(provider="strata"))
    with pytest.raises(ValueError):
        e.submit(job(**opts, category="architecture"))
    await provider_api.perform(
        e, provider_api.Action(action="enable", provider="strata")
    )
    with pytest.raises(ValueError):
        await provider_api.perform(
            e, provider_api.Action(action="limit", provider="strata", value=2)
        )
    codex = Fake("codex")
    e.providers.adapters["codex"] = codex
    p = e.cfg.allowed_projects["demo"]
    p.providers = ["kimi", "codex"]
    a.health = "PROVIDER_UNAVAILABLE"
    a.client = AsyncMock()
    a.client.inspect.side_effect = Failure("network")
    t = await submit(e, **opts)
    assert t["local_only"] and t["status"] == "WAITING_FOR_PROVIDER" and not codex.calls
    p.strata_codex_fallback = True
    assert not e.providers.choose(t)[0]
    assert (await submit(e, **opts))["owner"] == "codex"
    a.health = "CONFIGURED"
    async with a.lock:
        with pytest.raises(Failure):
            await a.invoke(e.cfg, None, "", None, None, guard=lambda: None)


@host
@run
async def test_board_readonly_and_loop(e):
    e.register(e.cwd, "demo")
    a = grant(e)
    calls = []

    class Client:
        async def inspect(self):
            return {"state": "idle", "queued": 0}

        async def request(self, path, body, effects):
            calls.append(body["messages"].copy())
            if not effects:
                return answer(tool())
            last = calls[-1][-1]
            assert last["tool_call_id"] == "one" and "return a-b" in last["content"]
            return answer()

    a.client = Client()
    before = (e.cwd / "app.py").read_bytes()
    center.perform(
        e,
        center.Action(
            action="card_create",
            id="demo",
            request_id="a" * 32,
            card=board.Card(
                title="inspect", criteria="find bug", status="READY", owner="strata"
            ),
        ),
    )
    center.perform(
        e, center.Action(action="card_dispatch", id="card-" + "a" * 32, version=1)
    )
    i = e.all()[0]["task_id"]
    await e.live[i]
    t = e.task(i)
    assert t["status"] == "COMPLETED" and t["owner"] == "strata" and t["local_only"]
    assert (
        t["result_revision"] == t["base_hash"]
        and (e.cwd / "app.py").read_bytes() == before
    )
    assert len(calls) == 2 and not t.get("approval")
    assert DUMMY not in json.dumps(provider_api.snapshot(e))
    with pytest.raises(ValueError):
        e.approve(i, t["result_revision"], "cannot promote")


@run
async def test_sanitized_health(e):
    def handle(req):
        if req.url.path == "/health":
            assert "authorization" not in req.headers
            return httpx.Response(
                200,
                json={
                    "model": strata.MODEL,
                    "max_context": 32768,
                    "status": "ok",
                    "images": False,
                    "loaded": True,
                    "api_key": True,
                },
            )
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": strata.MODEL}]})
        return httpx.Response(
            200,
            json={
                "loaded": True,
                "live": {
                    "queued": 0,
                    "state": "idle",
                    "requests": [{"private": "not public"}],
                    "path": "/etc",
                },
            },
        )

    a = grant(e)
    a.client = strata.Client(DUMMY, transport=httpx.MockTransport(handle))
    assert await a.inspect(e.cfg) == "CONFIGURED"
    assert a.metrics == {"state": "idle", "queued": 0}
    assert DUMMY not in json.dumps(center.strata_status(e))


@run
async def test_quarantine_and_idle(e):
    a = grant(e)
    entered = asyncio.Event()

    class Slow:
        state = "idle"

        async def inspect(self):
            return {"state": self.state, "queued": 0}

        async def request(self, *args, **kw):
            self.state = "generating"
            entered.set()
            await asyncio.sleep(20)

    a.client = Slow()
    i = e.submit(job(kind="analyze", provider="strata", role="researcher"))["task_id"]
    await asyncio.wait_for(entered.wait(), 3)
    e.cancel(i)
    e.live[i].cancel()
    await e.live[i]
    assert e.task(i)["status"] == "CANCELLED"
    await strata.reconcile(e, a)
    assert e.providers.pool(a)["state"] == "OPEN"
    t = await submit(e, kind="research", provider="strata", role="researcher")
    assert t["status"] == "WAITING_FOR_PROVIDER"
    a.client.state = "idle"
    await strata.reconcile(e, a)
    assert (
        e.providers.pool(a)["state"] == "CLOSED"
        and e.providers.choose(t)[0] == "strata"
    )
    e.providers.waiting(t, "uncertain")
    assert not e.providers.choose(t)[0]


@host
@run
async def test_registered_read_only_separate_from_cloud(e):
    from mcp.server.fastmcp.exceptions import ToolError

    from worker import strata_access, trees
    from worker.engine import Job
    from worker.server import build

    e.cfg.allowed_projects.clear()
    e.cfg.strata.enabled = True
    e.daemon = True
    pid = e.register(e.cwd, watch=True)
    wt = e.cwd.parent / "linked"
    trees.git(e.cwd, "worktree", "add", "--detach", str(wt), "HEAD")
    linked = e.register(wt, watch=True)
    assert not e.providers.strata_allowed(pid)
    assert strata_access.enroll(e)["granted"] == 2
    assert strata_access.enroll(e)["granted"] == 2
    assert not e.cfg.allowed_projects
    a = e.providers.adapters["strata"]
    a.checked = time.monotonic()
    a.health = "CONFIGURED"

    class Client:
        async def inspect(self):
            return {"state": "idle", "queued": 0}

        async def request(self, path, body, effects):
            if not effects:
                return answer(tool())
            assert "return a-b" in body["messages"][-1]["content"]
            return answer()

    a.client = Client()
    for project in (pid, linked):
        assert e.providers.strata_allowed(project)
        with pytest.raises(ValueError):
            e.project(project)
        args = {"project": project, "task": "read", "criteria": ["inspect"]}
        with pytest.raises(ValueError):
            e.submit(Job(**args, provider="kimi"))
        item = e.submit(
            Job(
                **args,
                provider="strata",
                kind="analyze",
                role="researcher",
                paths=["app.py"],
            )
        )
        await e.live[item["task_id"]]
        t = e.task(item["task_id"])
        assert t["status"] == "COMPLETED" and t["read_index"] and t["local_only"]
        table, _ = e.data(t)
        assert list(table) == ["app.py"]
        with pytest.raises(ValueError):
            strata_access.materialize(
                e.read_project(project), table, "head -c 4096 -- test_app.py", 4096
            )
        with pytest.raises(ToolError):
            await build(e).call_tool("agent_providers", {"task_id": t["task_id"]})
    cancelled = e.submit(
        Job(
            **args,
            provider="strata",
            kind="analyze",
            role="researcher",
            paths=["app.py"],
        )
    )
    cid = cancelled["task_id"]
    center.perform(e, center.Action(action="cancel", id=cid))
    if cid in e.live:
        await asyncio.gather(e.live[cid], return_exceptions=True)
    center.perform(e, center.Action(action="retry", id=cid))
    retried = e.task(cid)["retry_id"]
    await e.live[retried]
    assert e.task(retried)["status"] == "COMPLETED" and e.task(retried)["local_only"]
    x = e.cwd.parent / "unknown"
    x.mkdir()
    trees.git(x, "init", "-q")
    other = e.register(x, watch=True)
    assert not e.providers.strata_allowed(other)
    (wt / ".git").write_text("gitdir: ../unknown/.git\n")
    assert not e.providers.strata_allowed(linked)
    e.providers.save("strata-root/" + pid, revoked=True)
    assert not e.providers.strata_allowed(pid)


def test_snapshot_hints_are_not_grants(tmp_path):
    git = tmp_path / ".git"
    git.mkdir()
    assert center.snapshot_issue(tmp_path, "UNKNOWN") == "INCOMPLETE_GIT"
    (git / "objects").mkdir()
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    assert center.snapshot_issue(tmp_path, "UNKNOWN") == "HEAD_UNAVAILABLE"
    assert not center.snapshot_issue(tmp_path, "a" * 40)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".git").write_text("gitdir: ../.git/worktrees/linked\n")
    assert not center.snapshot_issue(linked, "UNKNOWN")


@run
async def test_last_turn_is_reserved_for_report(e):
    c = AsyncMock()
    execute = AsyncMock(return_value={"code": 0, "output": "fixture"})
    c.request.side_effect = [answer(tool()), answer()]
    _, report, _ = await strata.dialogue(c, "read", execute, lambda: None, 2)
    assert report["summary"] == "inspected"
    assert c.request.await_count == 2
    body = c.request.await_args.args[1]
    assert "tools" not in body and body["response_format"] == strata.SCHEMA
    assert body["messages"][-2]["content"] == "fixture"
    incomplete = answer()
    incomplete["choices"][0]["message"]["content"] = '{"summary":"INCOMPLETE no input"}'
    for result in (answer(tool()), incomplete):
        c.request.side_effect = [result]
        with pytest.raises(Failure, match="incomplete"):
            await strata.dialogue(c, "read", execute, lambda: None, 1)
    execute.assert_awaited_once()


@run
async def test_resume_incomplete_preserves_lease_and_scope(e):
    from mcp.server.fastmcp.exceptions import ToolError

    from worker.server import build

    e.register(e.cwd, "demo")
    e.cfg.allowed_projects["demo"].providers = ["codex", "kimi"]
    a = grant(e)
    a.client = AsyncMock()
    a.client.inspect.return_value = {"state": "idle", "queued": 0}
    a.client.request.side_effect = Failure("incomplete")
    m = build(e)
    i = (
        await m.call_tool(
            "project_delegate",
            {
                "task": "inspect",
                "criteria": ["sum"],
                "kind": "analyze",
                "provider": "strata",
                "paths": ["app.py"],
            },
        )
    )[1]["task_id"]
    await e.live[i]
    await asyncio.sleep(0)
    old = e.task(i)
    assert old["status"] == "WAITING_FOR_PROVIDER" and old["reason"] == "incomplete"
    req = {"task_id": i, "followup": "report briefly"}
    with (
        patch.object(e.providers, "stopped", return_value=False),
        pytest.raises(ToolError),
    ):
        await m.call_tool("kimi_resume", req)
    assert e.task(i)["status"] == "WAITING_FOR_PROVIDER"
    a.client.request.side_effect = None
    a.client.request.return_value = answer()
    with patch.object(e, "start"):
        result = (await m.call_tool("kimi_resume", req))[1]
    queued = e.task(i)
    assert queued["read_retry"] == "pending"
    e.providers.waiting(queued, "node_busy")
    assert e.providers.choose(e.task(i))[0] == "strata"
    e.providers.tick()
    assert result["task_id"] == i
    if i in e.live:
        await e.live[i]
    t = e.task(i)
    assert len(e.all()) == 1 and t["status"] == "COMPLETED" and t["owner"] == "strata"
    assert len(t["attempts"]) == 2 and t["attempts"][0] == old["attempts"][0]
    assert t["local_only"] and not t.get("approval")
    assert all(
        t[x] == old[x]
        for x in (
            "paths",
            "project",
            "task",
            "criteria",
            "base_revision",
            "result_revision",
            "read_pin",
            "scope_policy",
        )
    )
