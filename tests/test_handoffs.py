"""Cross-project mail only after one authenticated, content-specific operator action."""

import asyncio
import json
import shutil

import httpx
import pytest

from worker import handoffs
from worker.center import ORIGIN, app_for
from worker.engine import client_dir

from .test_coordination import api, hook, setup
from .test_file_view import commit
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


async def draft(e):
    setup(e)
    hook(e, "alice")
    other = e.cwd.parent / "sibling"
    shutil.copytree(e.cwd, other)
    e.cfg.allowed_projects["sibling"] = e.cfg.allowed_projects["demo"].model_copy(
        update={"path": str(other)}
    )
    e.register(other, "sibling")
    token = client_dir.set(other)
    try:
        hook(e, "bob")
    finally:
        client_dir.reset(token)
    fields = {
        "target": "sibling",
        "key": "handoff-001",
        "kind": "interface",
        "note": "Use revision field for version queries",
        "revision": (await api(e, "alice", "peers"))["revision"],
    }
    res = await api(e, "alice", "propose", **fields)
    assert res["state"] == "PENDING"
    assert await api(e, "alice", "propose", **fields) == res
    assert not (await api(e, "alice", "peers"))["peers"]
    assert e.db.execute("SELECT COUNT(*) FROM coord_mail").fetchone()[0] == 0
    return other, fields, res["draft"]


@run
async def test_control_only_and_receipt(e):
    other, fields, ident = await draft(e)
    with pytest.raises(ValueError):
        await api(e, "alice", "propose", **fields, approved=True)
    with pytest.raises(ValueError):
        await api(e, "alice", "propose", **(fields | {"note": "new message"}))
    with pytest.raises(ValueError):
        await api(e, "alice", "send", **fields)
    app = app_for(e)
    endpoint = "/api/coordination/drafts"
    apply = "/api/coordination/decision"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        assert (await c.get(endpoint)).status_code == 401
        for role in ["read", "control"]:
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            data = await c.get(endpoint)
            if role == "read":
                assert data.status_code == 403
                assert "draft_counts" not in (await c.get("/api/monitor")).json()
        assert (await c.get("/api/monitor")).json()["draft_counts"] == {"demo": 1}
        (item,) = data.json()["drafts"]
        assert item["note"] == fields["note"]
        (option,) = item["recipients"]
        body = {"action": "send", "id": ident, "destination": option["destination"]}
        assert (await c.post(apply, json=body)).status_code == 403
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        assert (await c.post(apply, json=body | {"note": "changed"})).status_code in (
            409,
            422,
        )
        assert (
            await c.post(apply, json=body | {"destination": "0" * 64})
        ).status_code == 409
        a, b = await asyncio.gather(c.post(apply, json=body), c.post(apply, json=body))
        assert a.status_code == b.status_code == 200 and a.json() == b.json()
        assert (await c.get(endpoint)).json()["drafts"] == []
        assert e.db.execute("SELECT COUNT(*) FROM coord_mail").fetchone()[0] == 1
        assert (
            await c.post(apply, json={"action": "reject", "id": ident})
        ).status_code == 409
    token = client_dir.set(other)
    try:
        (msg,) = (await api(e, "bob", "read"))["items"]
        assert msg["from_project"] == "demo" and msg["untrusted_note"] == fields["note"]
        await api(e, "bob", "ack", ids=[msg["seq"]])
    finally:
        client_dir.reset(token)
    (one,) = (await api(e, "alice", "sent"))["handoffs"]
    assert one["ack"] and one["seq"] == msg["seq"]
    assert fields["note"] not in json.dumps(e.events())


@run
async def test_revision_and_rejection(e):
    other, _, ident = await draft(e)
    (item,) = await handoffs.pending(e, lambda: None)
    choice = handoffs.Choice(
        id=ident, action="send", destination=item["recipients"][0]["destination"]
    )
    (other / "notes.md").write_text("different")
    commit(other)
    with pytest.raises(ValueError):
        await handoffs.decide(e, choice, lambda: None)
    reject = handoffs.Choice(id=ident, action="reject")
    assert (await handoffs.decide(e, reject, lambda: None))["state"] == "REJECTED"
    with pytest.raises(ValueError):
        await handoffs.decide(e, choice, lambda: None)
    assert e.db.execute("SELECT count(*) FROM coord_mail").fetchone()[0] == 0


@run
async def test_stale_and_revoked(e):
    _, _, ident = await draft(e)
    (item,) = await handoffs.pending(e, lambda: None)
    choice = handoffs.Choice(
        id=ident, action="send", destination=item["recipients"][0]["destination"]
    )
    e.cfg.allowed_projects["sibling"].providers = []
    with pytest.raises(ValueError):
        await handoffs.decide(e, choice, lambda: None)
    e.db.execute("UPDATE coord_drafts SET expires=0")
    assert not await handoffs.pending(e, lambda: None)
    assert not (await api(e, "alice", "sent"))["handoffs"]
    assert e.db.execute("SELECT count(*) FROM coord_mail").fetchone()[0] == 0


@run
async def test_busy_writer_rechecks_git(e):
    from worker import store

    other, _, ident = await draft(e)
    (item,) = await handoffs.pending(e, lambda: None)
    choice = handoffs.Choice(
        id=ident, action="send", destination=item["recipients"][0]["destination"]
    )
    original = store.immediate_writer
    attempts = 0

    def busy_once(engine):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            (other / "notes.md").write_text("new HEAD during contention")
            commit(other)
            raise store.WriterBusy()
        return original(engine)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(store, "immediate_writer", busy_once)
        with pytest.raises(ValueError, match="revision changed"):
            await handoffs.decide(e, choice, lambda: None)
    assert attempts == 1
    assert e.db.execute("SELECT count(*) FROM coord_mail").fetchone()[0] == 0


@run
async def test_old_local_send_fingerprint_survives_upgrade(e):
    from worker import coordination, trees

    from .test_coordination import letter

    fields = await letter(e)
    message = await api(e, "alice", "send", **fields)
    old = coordination.Request(action="send", **fields).model_dump(exclude={"target"})
    scope = coordination.access(e, "demo")[0]
    legacy = trees.digest([scope, fields["recipient"], old])
    e.db.execute("UPDATE coord_mail SET fingerprint=?", (legacy,))
    assert await api(e, "alice", "send", **fields) == {
        "seq": message["seq"],
        "duplicate": True,
    }


@run
async def test_refresh_hides_previous_note_if_revoked_while_reading_next(e):
    _, fields, _ = await draft(e)
    await api(e, "alice", "propose", **(fields | {"key": "handoff-002"}))
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 2:
            e.cfg.allowed_projects["sibling"].providers = []

    notes = await handoffs.pending(e, check)
    assert len(notes) == 2
    assert all("note" not in n and not n["recipients"] for n in notes)
