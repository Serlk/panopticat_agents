import asyncio
from unittest.mock import patch

import pytest

from worker import adapters, providers, runtime
from worker.engine import Engine
from worker.provider_api import Action, perform

from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, job, run, submit


class Fake(adapters.AgentProvider):
    """Controlled fake invocation. No subscription calls."""

    capabilities = adapters.Codex.capabilities

    def __init__(self, id, action=None, pool=None, local=False):
        super().__init__(id, id, pool)
        self.action = action
        self.calls = []
        if local:
            self.billing = "local"

    def probe(self, cfg):
        return "CONFIGURED"

    async def invoke(self, cfg, folder, prompt, sid, execute):
        self.calls.append((prompt, sid))
        if isinstance(self.action, str):
            raise runtime.Failure(self.action)
        if self.action:
            return await self.action(cfg, folder, prompt, sid, execute)
        return "session", {"summary": "done"}, 1


def configure(e, *agents):
    e.providers.adapters = {a.id: a for a in agents}
    e.cfg.allowed_projects["demo"].providers = [a.id for a in agents]
    for a in agents:
        e.providers.save("provider/" + a.id, enabled=True)


@run
async def test_bidirectional(e):
    for first, second in [("kimi", "codex"), ("codex", "kimi")]:
        e.db.execute("DELETE FROM provider_state")
        e.db.execute("UPDATE breaker SET state='CLOSED',reason='',next=0")
        a = Fake(first, "quota")
        b = Fake(second)
        configure(e, a, b)
        assert e.providers.lead() == "codex"
        t = await submit(e, provider=first, kind="research")
        assert t["status"] == "COMPLETED" and t["owner"] == second
        assert e.providers.lead() == second
        assert len(a.calls) == len(b.calls) == 1 and b.calls[0][1] is None
        assert "checkpoint" in b.calls[0][0]
        assert [x["provider"] for x in t["attempts"]] == [first, second]
        assert t["attempts"][0]["end"] <= t["attempts"][1]["at"]
        assert e.providers.pool(a)["state"] == "OPEN"
        assert e.providers.pool(b)["state"] == "CLOSED"
        await submit(e, provider=first, kind="analyze")
        assert len(a.calls) == 1
        e2 = Engine(e.cfg, e.cwd)
        assert e2.providers.pool(a)["state"] == "OPEN"
        assert e2.task(t["task_id"])["attempts"] == t["attempts"]


@run
async def test_new_provider_pool_and_local(e):
    a = Fake("a", "quota", "pool")
    b = Fake("b", pool="pool")
    c = Fake("c", local=True)
    for x in [a, b, c]:
        e.providers.register(x)
        await perform(e, Action(action="enable", provider=x.id))
    e.cfg.allowed_projects["demo"].providers = ["a", "b", "c"]
    t = await submit(e, kind="research", provider="a")
    assert t["owner"] == "c" and not b.calls
    assert e.providers.pool(b)["state"] == "OPEN"
    t = await submit(
        e, kind="analyze", local_only=True, required_capabilities=["fast_gpu"]
    )
    assert t["status"] == providers.WAIT and t["owner"] == "unassigned"
    assert e.cancel(t["task_id"])["status"] == "CANCELLED"
    c.billing = "paid_api"
    assert (await submit(e, kind="analyze", local_only=True))[
        "status"
    ] == providers.WAIT
    with pytest.raises(ValueError):
        e.providers.register(c)


@run
async def test_grants_and_idempotence(e):
    a, b = Fake("kimi", "auth"), Fake("codex")
    configure(e, a, b)
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    j = job(kind="analyze", request_id="1" * 32)
    i = e.submit(j)["task_id"]
    assert i == e.submit(j)["task_id"]
    await e.live[i]
    assert len(e.all()) == 1 and e.task(i)["status"] == providers.WAIT and not b.calls
    assert not e.providers.pool(a)["next"]
    with pytest.raises(ValueError):
        e.submit(j.model_copy(update={"task": "other"}))
    e.cfg.allowed_projects["demo"].providers.append("codex")
    e.db.execute("INSERT INTO units VALUES('pending',?,0)", (i,))
    e.providers.tick()
    assert i not in e.live
    e.db.execute("DELETE FROM units")
    e.providers.tick()
    await e.live[i]
    assert e.task(i)["owner"] == "codex" and len(b.calls) == 1


@run
async def test_lead_restore_and_drain(e):
    started = asyncio.Event()
    release = asyncio.Event()

    async def pause(*args):
        started.set()
        await release.wait()
        return "s", {"summary": "ok"}, 12

    a, b = Fake("codex"), Fake("kimi", pause)
    configure(e, a, b)
    await perform(e, Action(action="disable", provider="codex"))
    assert e.providers.lead() == "kimi"
    i = e.submit(job(kind="analyze"))["task_id"]
    await started.wait()
    await perform(e, Action(action="enable", provider="codex"))
    assert e.providers.lead() == "kimi" and e.task(i)["owner"] == "kimi"
    await perform(e, Action(action="lead", provider="codex"))
    await perform(e, Action(action="drain", provider="kimi"))
    assert e.providers.options("kimi")["draining"]
    release.set()
    await e.live[i]
    e.providers.tick()
    assert (
        not e.providers.options("kimi")["enabled"]
        and e.task(i)["status"] == "COMPLETED"
    )
    assert e.providers.lead() == "codex"


@host
@run
async def test_partial_and_gate(e):
    async def partial(c, f, p, s, execute):
        await execute("echo '# part' >> app.py")
        raise runtime.Failure("quota")

    configure(e, Fake("kimi", partial), Fake("codex", fix))
    t = await submit(e)
    i = t["task_id"]
    assert t["status"] == "REVIEW_PENDING" and set(t["authors"]) == {"kimi", "codex"}
    assert "# part" in e.diff(i)["untrusted_diff"]
    assert (await e.test(i))["exit"] == 0
    rev = t["result_revision"]
    with pytest.raises(ValueError):
        e.approve(i, rev, "author forged review")
    with pytest.raises(ValueError):
        e.apply(i, rev)
    assert e.task(i)["status"] == "REVIEW_PENDING"
    e._approve(i, rev, "verified diff and arithmetic", "human")
    assert e.apply(i, rev)["commit"] == e.apply(i, rev)["commit"]


@run
async def test_provider_http(e):
    import httpx

    from worker.center import ORIGIN, app_for

    e.register(e.cwd, "demo")
    a, b = Fake("codex"), Fake("kimi")
    configure(e, a, b)
    await perform(e, Action(action="disable", provider="codex"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e, None)),
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
    ) as c:
        assert (await c.get("/api/providers")).status_code == 401
        code = (await c.post("/api/session", json={})).json()["code"]
        e.pair({"code": code, "role": "control"})
        payload = {
            "action": "submit",
            "project": "demo",
            "task": "read fixture",
            "criteria": ["ok"],
            "kind": "analyze",
            "request_id": "a" * 32,
        }
        assert (await c.post("/api/providers", json=payload)).status_code == 403
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        i = (await c.post("/api/providers", json=payload)).json()["task_id"]
        if i in e.live:
            await e.live[i]
        assert e.task(i)["owner"] == "kimi"
        assert (await c.get("/api/providers")).json()["lead"] == "kimi"
        assert (
            await c.post("/api/providers", json={"action": "approve", "role": "human"})
        ).status_code != 200
        assert (await c.post("/api/providers", json=payload)).json()["task_id"] == i


def test_adapters_no_api(e):
    assert (
        adapters.Codex("codex", "Codex").probe(e.cfg) == "SECURITY_BLOCKED"
        or not adapters.CODEX.exists()
    )
    assert adapters.Kimi("kimi", "Kimi").negotiate(["external_shell"]) == "UNSUPPORTED"
    assert adapters.CatalogOnly("extra", "extra").probe(e.cfg) == "UNSUPPORTED"


@run
async def test_probe_release_cancel_and_restart(e):
    a = Fake("codex")
    configure(e, a)
    with patch.object(e, "start"):
        i = e.submit(job(kind="research"))["task_id"]
    t = e.task(i)
    t.update(
        status="RUNNING",
        owner="codex",
        pool=a.pool,
        attempts=[{"provider": "codex", "at": 1, "delivery": "PREPARED"}],
    )
    e.save(t)
    e.providers.save("pool/" + a.pool, state="HALF_OPEN", probe=i)
    await e.recover()
    assert not e.providers.pool(a)["probe"]
    assert e.providers.choose(e.task(i))[0] == "codex"
    e.signal(i, "cancel")
    e.signal(i, "quota")
    assert (
        e.db.execute("SELECT reason FROM signals WHERE id=?", (i,)).fetchone()[0]
        == "cancel"
    )
    e.providers.save("pool/" + a.pool, state="HALF_OPEN", probe="stale")
    e.providers.reconcile_probes()
    assert not e.providers.pool(a)["probe"]


@run
async def test_local_only_mcp_and_takeover(e):
    from mcp.server.fastmcp.exceptions import ToolError

    from worker.server import build

    configure(e, Fake("codex"))
    t = await submit(e, kind="analyze", local_only=True)
    i = t["task_id"]
    m = build(e)
    for name in (
        "agent_providers",
        "kimi_collect",
        "kimi_diff",
        "kimi_artifact",
        "kimi_logs",
    ):
        with pytest.raises(ToolError, match="client access denied"):
            await m.call_tool(
                name,
                {"task_ids": [i]}
                if name == "kimi_collect"
                else (
                    {"task_id": i, "index": 0}
                    if name == "kimi_artifact"
                    else {"task_id": i}
                ),
            )
    with pytest.raises(ValueError, match="client not allowed"):
        await e.takeover(i)
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    assert not e.providers.data_allowed(dict(t, local_only=False), "codex", client=True)
