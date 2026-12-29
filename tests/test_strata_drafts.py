"""Only synthetic local providers and disposable repositories."""

import asyncio
import json
from unittest.mock import patch

import pytest

from worker import cloud, file_view, strata, supervision
from worker.engine import Job
from worker.server import build

from .test_strata import answer, grant
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


class Local:
    def __init__(self):
        self.payload = {"summary": "Plan one utility"}
        self.calls = []
        self.probes = 0

    async def inspect(self):
        self.probes += 1
        return {"state": "idle", "queued": 0}

    async def request(self, path, body, effects):
        self.calls.append(body)
        result = answer()
        result["choices"][0]["message"]["content"] = json.dumps(self.payload)
        return result


def setup(e):
    e.register(e.cwd, "demo")
    a = grant(e)
    a.client = Local()
    return a


def script(**kw):
    args = {
        "project": "demo",
        "provider": "strata",
        "kind": "task",
        "role": "researcher",
        "complexity": "small",
        "script_name": "sample.py",
        "task": "Create a short script",
        "criteria": ["print test"],
        "paths": ["app.py"],
    }
    return Job(**(args | kw))


async def finish(e, i):
    if i in e.live:
        await e.live[i]
    return e.task(i)


@run
async def test_script_plan_review_feedback(e):
    a = setup(e)
    m = build(e)
    args = script().model_dump(
        include={
            "kind",
            "provider",
            "script_name",
            "task",
            "criteria",
            "complexity",
            "paths",
        }
    )
    i = (await m.call_tool("project_delegate", args))[1]["task_id"]
    t = await finish(e, i)
    assert (t["status"], t["phase"]) == ("REVIEW_PENDING", "plan"), t["reason"]
    assert t["local_only"] and not t.get("changed")
    assert "def add" in a.client.calls[0]["messages"][-1]["content"]
    a.client.payload = {"summary": "Draft", "script": "print('test')\n"}
    e.feedback(i, "Plan checked", plan=True)
    t = await finish(e, i)
    assert t["status"] == "REVIEW_PENDING" and t["authors"] == ["strata"], t["reason"]
    assert not any("tools" in x for x in a.client.calls)
    assert t["changed"] == ["sample.py"] and not (e.cwd / "sample.py").exists()
    base, result = e.data(t)
    assert base == {} and result["sample.py"][0] == "100644"
    rev = t["result_revision"]
    assert (
        file_view.result_snapshot(e, "demo", i, "sample.py", rev)["content"]
        == "print('test')\n"
    )
    with pytest.raises(ValueError):
        e.approve(i, rev, "Review skipped")
    with pytest.raises(ValueError):
        await e.test(i)
    with pytest.raises(ValueError):
        await e.refresh(i)
    with pytest.raises(ValueError):
        e.apply(i, rev)
    a.client.payload["script"] = "print('updated')\n"
    e.feedback(i, "Update text")
    t = await finish(e, i)
    assert t["status"] == "REVIEW_PENDING" and t["result_revision"] != rev
    assert "print('test')" in a.client.calls[-1]["messages"][-1]["content"]
    with pytest.raises(ValueError):
        e.acknowledge(i, "demo", rev, t["updated"], proposal_only=True)
    e.acknowledge(i, "demo", t["result_revision"], t["updated"], proposal_only=True)
    assert e.task(i)["status"] == "PROPOSAL_ACCEPTED" and not e.task(i)["approval"]
    assert not (e.cwd / "sample.py").exists()


@run
async def test_script_rejects_bad_scope_and_tool_calls(e):
    a = setup(e)
    for name in (
        "../sample.py",
        "/tmp/x.sh",
        "x.txt",
        "b.py.exe",
        ".env",
        "a/b.sh",
        "a.py\n",
    ):
        with pytest.raises(ValueError):
            script(script_name=name)
    for kw in (
        {"script_name": "secret_tool.py"},
        {"risk": "critical"},
        {"kind": "analyze"},
        {"provider": "kimi"},
        {"role": "developer"},
        {"paths": ["."]},
        {"complexity": "large"},
    ):
        with pytest.raises(ValueError):
            e.submit(script(**kw), allow_local_routing=True)
    a.client.payload = {"summary": "No", "script": "x", "path": "/tmp/forbidden"}
    i = e.submit(script(), allow_local_routing=True)["task_id"]
    t = await finish(e, i)
    assert t["status"] in ("WAITING_FOR_PROVIDER", "FAILED") and not t.get("changed")
    assert e.data(t) == ({}, {})
    assert not e.providers.choose(t)[0]


@run
async def test_trial_and_rating(e):
    setup(e)
    opts = {
        "kind": "analyze",
        "role": "researcher",
        "complexity": "small",
        "paths": ["app.py"],
    }
    read = job(**opts)
    assert supervision.local_route(e, read) == "TRIAL"
    assert supervision.local_route(e, job(**opts, risk="critical")) == "TASK_UNSUITABLE"
    for idx in range(3):
        i = e.submit(read, allow_local_routing=True)["task_id"]
        assert supervision.local_route(e, read) == "TRIAL_PENDING"
        t = await finish(e, i)
        assert (
            t["status"] == "COMPLETED" and t["owner"] == "strata" and t["local_only"]
        ), t["reason"]
        assert supervision.local_route(e, read) == "TRIAL_PENDING"
        supervision.rate(e, i, supervision.stamp(t), 1)
    assert supervision.local_route(e, read) == "QUALIFIED"
    supervision.rate(e, i, supervision.stamp(t), -1)
    assert supervision.local_route(e, read) == "QUALITY_HOLD"
    e.providers.save("strata-root/demo", revoked=True)
    assert supervision.local_state(e, "demo") == "ACCESS_DENIED"


@run
async def test_freshness(e):
    a = setup(e)
    a.health = "PROVIDER_UNAVAILABLE"

    class Node:
        def __init__(self):
            self.status = {"loaded": True, "active": 1, "queued": 0}

        def admission(self, *, existing=False):
            return "node_busy" if self.status["active"] else ""

        async def poll(self, force=False):
            assert force
            self.status["active"] = 0

    a.node = Node()
    assert a.probe(e.cfg) == "BUSY"
    m = build(e)
    args = {"category": "source_analysis", "complexity": "small", "paths": ["app.py"]}
    route = (await m.call_tool("project_routing_explain", args))[1]["strata"]
    assert route == {"availability": "AVAILABLE", "auto": "TRIAL"}
    assert a.client.probes == 1 and not a.client.calls
    e.providers.save("provider/strata", paused=True)
    await strata.refresh(e)
    assert a.client.probes == 1 and supervision.local_state(e, "demo") == "PAUSED"
    a.health = "AUTH_REQUIRED"
    e.providers.save("pool/strata", state="OPEN", reason="auth")
    await strata.refresh(e, force=True)
    assert a.client.probes == 2 and a.health == "CONFIGURED"
    assert e.providers.pool(a)["state"] == "OPEN"
    e.providers.save("provider/strata", enabled=False)
    assert supervision.local_state(e, "demo") == "DISABLED"


@run
async def test_parallel_preflight(e):
    a = setup(e)
    a.health = "PROVIDER_UNAVAILABLE"
    original = a.client.inspect

    async def delayed():
        await asyncio.sleep(0.03)
        return await original()

    a.client.inspect = delayed

    async def check():
        await strata.refresh(e)
        return a.probe(e.cfg)

    assert await asyncio.gather(check(), check()) == ["CONFIGURED", "CONFIGURED"]
    assert a.client.probes == 1


@run
async def test_inherited_safe_trial(e):
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        setup(e)
        e.cfg.allowed_projects = {}
        e.cfg.registered_cloud_providers = ["codex", "kimi"]
        e.register(e.cwd, "demo")
        j = job(kind="analyze", role="researcher", complexity="small", paths=["app.py"])
        assert e.project("demo").safe_only
        assert supervision.local_route(e, j, shared=True) == "TRIAL"
        i = e.submit(j, allow_local_routing=True, shared_scope=True)["task_id"]
        t = await finish(e, i)
        assert (
            t["mode"] == "SAFE"
            and t["status"] == "COMPLETED"
            and t["owner"] == "strata"
        )
        assert supervision.local_route(e, j, shared=True) == "TRIAL_PENDING"
        for fields in ({"status": "CANCELLED"}, {"cleaned": True}):
            e.db.execute(
                "UPDATE jobs SET body=? WHERE id=?", (json.dumps(t | fields), i)
            )
            assert supervision.local_route(e, j, shared=True) == "TRIAL"
        e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(t), i))
        assert supervision.local_route(e, j, shared=True) == "TRIAL_PENDING"
        e.cfg.default_mode = "SAFE"
        assert supervision.local_route(e, j, shared=True) == "PROJECT_POLICY"
