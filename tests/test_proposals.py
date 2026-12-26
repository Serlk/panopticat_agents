import json
import re

import pytest
from worker import adapters, board, center, proposals, trees
from worker.server import build

from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, pages, run, submit


def test_output_boundary():
    for message in [
        "{}",
        "[]",
        '{"summary":"a","edits":[],"edits":[]}',
        '{"summary":"ok","edits":1}',
    ]:
        with pytest.raises(ValueError):
            proposals.report(message)
    m = (
        json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": '{"summary":"ok","edits":[]}',
                },
            }
        ).encode()
        + b"\n"
    )
    end = b'{"type":"turn.completed"}\n'
    assert adapters.codex_result(m + end, proposal=True)[1]["summary"] == "ok"
    for incomplete in [m, end + m, m + end + m]:
        with pytest.raises(ValueError):
            adapters.codex_result(incomplete, proposal=True)


def setup(e, edits, stale=False, dry=False):
    async def invoke(cfg, folder, prompt, sid, execute):
        assert cfg._proposal and cfg._discard_workspace_changes
        if dry:
            await execute("echo should-disappear > ignored.txt")
        rev = re.search("Copy base_digest exactly: ([0-9a-f]{64})", prompt)[1]
        return (
            None,
            {
                "summary": "APPROVED",
                "base_digest": "old" if stale else rev,
                "edits": edits,
            },
            123,
        )

    codex = Fake("codex", invoke)
    codex.proposes_edits = True
    configure(e, codex)


@host
@run
async def test_proposal_gate(e):
    setup(
        e,
        [
            {"op": "create", "path": "info.md", "after": "text"},
            {"op": "replace", "path": "app.py", "before": "a-b", "after": "a+b"},
        ],
        dry=True,
    )
    t = await submit(e, provider="codex")
    assert t["status"] == "REVIEW_PENDING" and t["authors"] == ["codex"]
    a, b = e.data(t)
    assert set(t["changed"]) == {"info.md", "app.py"}
    assert "ignored.txt" not in b and trees.raw(b["info.md"]) == b"text"
    assert b"a+b" in trees.raw(b["app.py"]) and b"a-b" in trees.raw(a["app.py"])
    assert not (e.cwd / "info.md").exists()
    i = t["task_id"]
    pages(e, i)
    assert (await e.test(i))["exit"] == 0
    with pytest.raises(ValueError):
        e.approve(i, t["result_revision"], "Self approval is not permitted")
    assert not e.task(i).get("approval")


@host
@run
async def test_reject_atomic(e):
    for bad in [
        {"op": "create", "path": "../outside", "after": "x"},
        {"op": "create", "path": ".env", "after": "x"},
        {"op": "create", "path": "s.txt", "after": "password=fixture-secret-word"},
        {"op": "replace", "path": "app.py", "before": "a", "after": "z"},
        {"op": "delete", "path": "app.py", "before": "bad"},
        {"op": "create", "path": "binary", "after": "\0"},
        {"op": "create", "path": "new.md", "after": "again"},
        {"op": "symlink", "path": "a", "after": "/outside"},
    ]:
        setup(e, [{"op": "create", "path": "new.md", "after": "text"}, bad])
        t = await submit(e, provider="codex")
        assert (
            t["status"] == "FAILED"
            and t["base_hash"] == t["result_revision"]
            and not t["authors"]
        )
    for stale in (True, False):
        setup(e, [{"op": "create", "path": "other.md", "after": "x"}], stale=stale)
        t = await submit(e, provider="codex", paths=["app.py"])
        assert t["status"] == "FAILED" and t["result_revision"] == t["base_hash"]


@run
async def test_progress_chat(e):
    configure(e, Fake("codex"))
    m = build(e)

    async def mark(stage, version=0):
        return (
            await m.call_tool(
                "project_progress",
                {
                    "key": "asset",
                    "title": "Test chat",
                    "stage": stage,
                    "version": version,
                },
            )
        )[1]

    first = await mark("planning")
    lookup = (
        await build(e).call_tool(
            "project_progress", {"key": "asset", "stage": "status"}
        )
    )[1]
    assert lookup == dict(first, title="Test chat")
    assert await mark("planning") == first
    final = await mark("testing", 1)
    assert first["id"] == final["id"] and final["version"] == 2
    with pytest.raises(Exception, match="stale report"):
        await mark("done", 1)
    rows = (await m.call_tool("project_manage", {"action": "tasks"}))[1]["tasks"]
    assert len(rows) == 1 and rows[0]["version"] == 2 and rows[0]["phase"] == "testing"
    assert rows[0]["source"] == "progress" and not list(e.all())
    with pytest.raises(ValueError):
        board.prepare(
            e,
            center.Action(
                action="card_update", id=first["id"], version=2, card={"title": "fake"}
            ),
        )
    for key in ["../bad", "", "BAD"]:
        with pytest.raises(ValueError):
            board.progress(e, "demo", key, "Test", "done", 2)
    assert (await mark("done", 2))["version"] == 3
    assert not e.live
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    with pytest.raises(Exception, match="not permitted"):
        await mark("review", 3)


@host
@run
async def test_ui_readiness_and_bound_plan(e):
    import httpx

    async def plan(*args):
        return None, {"summary": "Prepare changes. " * 80 + "LAST STEP"}, 1

    configure(e, Fake("codex", plan))
    e.register(e.cwd, "demo")
    app = center.app_for(e)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=center.ORIGIN
    ) as c:
        c.headers["Origin"] = center.ORIGIN
        for role in ["read", "control"]:
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            receipt = await c.get("/api/readiness/demo")
            if role == "read":
                assert receipt.status_code == 403
            else:
                assert receipt.status_code == 200 and receipt.json()[
                    "head"
                ] == trees.head(e.cwd)
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        t = await submit(e, mode="SAFE", provider="codex")
        assert t["phase"] == "plan" and t["status"] == "REVIEW_PENDING"
        assert center.view(t)["plan"].endswith("LAST STEP")
        request = {
            "action": "accept_plan",
            "task_id": t["task_id"],
            "expected_revision": t["result_revision"],
            "expected_updated": t["updated"],
        }
        for wrong in [{"expected_updated": 0}, {"expected_revision": "old"}]:
            assert (
                await c.post("/api/providers", json=request | wrong)
            ).status_code == 409
            assert e.task(t["task_id"])["phase"] == "plan"
        setup(e, [{"op": "create", "path": "description.md", "after": "example"}])
        assert (await c.post("/api/providers", json=request)).status_code == 200
        await e.live[t["task_id"]]
        final = e.task(t["task_id"])
        assert (
            final["status"] == "REVIEW_PENDING"
            and final["phase"] == "task"
            and final["authors"] == ["codex"]
        )
        assert not final.get("approval") and not (e.cwd / "description.md").exists()
        assert (await c.post("/api/providers", json=request)).status_code == 409
