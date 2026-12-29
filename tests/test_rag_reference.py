"""Real tool-free advisor queue, temporary databases, local fake model."""

import asyncio
import json
import sqlite3
import time
from unittest.mock import patch

import pytest

from worker import cache_evidence, center, lab_artifacts, lab_backup, rag_advisor
from worker import lab_registry as reg
from worker import rag_reference as refs
from worker.engine import Engine

from .test_monitor_history import paired
from .test_rag_advisor import SPEC, prepare
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


async def proposal(e):
    async def local(*_):
        return None, SPEC | {"title": "Проверить кэш MCP на тестовом корпусе"}, 48

    c, k = prepare(e, local)
    for _ in range(6):
        e.emit(
            "RAG_CONTEXT",
            source="memory",
            project="demo",
            at=time.time() - 60,
            payload={
                "duration_ms": 1000,
                "selected": 0,
                "surface": "mcp",
                "mode": "BUSY",
            },
        )
    rag_advisor.tick(e)
    assert e.rag_state == "QUEUED"
    await asyncio.gather(*e.live.values())
    assert len(c.calls) == 1 and not k.calls
    t = e.all()[0]
    assert t["status"] == "COMPLETED" and t["rag_sample"]["family"] == "legacy"
    return t


def action(t, name="attach", version=0):
    return {
        "action": name,
        "version": version,
        "proposal": t["rag_proposal"],
        "reference": cache_evidence.reference(),
        "confirmed": name != "inspect",
    }


def endpoint(t):
    return f"/api/advisor/demo/{t['task_id']}/reference"


async def change(e, t, name="attach", version=0):
    kwargs = action(t, name, version)
    if name == "withdraw":
        kwargs["receipt"] = reg.fetch(
            e, reg.scope(e, "demo"), refs.KIND, t["task_id"], version
        )["digest"]
    return await refs.execute(
        e,
        "demo",
        t["task_id"],
        refs.RequestData(**kwargs),
        lambda: None,
    )


@run
async def test_exact_shadow_reference(e):
    t = await proposal(e)
    assert (await change(e, t, "inspect"))["state"] == "UNLINKED"
    responses = await asyncio.gather(change(e, t), change(e, t))
    assert responses[0] == responses[1] == await change(e, t)
    saved = responses[0]
    assert (
        saved["version"] == 1
        and saved["state"] == "ATTACHED"
        and saved["origin"] == "SEALED"
    )
    assert (
        saved["mode"] == "SHADOW" and saved["review"] == "INDEPENDENT_REVIEW_REQUIRED"
    )
    assert e.all() == [t]
    timeline = lab_artifacts.timeline(e, "demo", time.time() + 1, 10)
    assert len(timeline) == 1 and timeline[0]["event"] == "LAB_RAG_REFERENCE_ATTACHED"
    assert timeline[0]["digest"] == saved["digest"]
    ns = reg.scope(e, "demo")
    raw = reg.read(e.root, ns, saved["digest"])
    assert SPEC["process"] not in raw.decode("unicode_escape")
    meta = json.loads(raw)["meta"]
    assert (
        meta["reports"] == cache_evidence.PINS and meta["sample"] == t["order_digest"]
    )
    assert all(t["rag_proposal"] not in str(event) for event in e.events())
    lab_backup.verify(e)
    again = Engine(e.cfg, e.cwd)
    try:
        assert await change(again, t, "inspect") == saved
        withdrawn = await change(again, t, "withdraw", 1)
        assert withdrawn["version"] == 2 and withdrawn["state"] == "WITHDRAWN"
        assert await change(again, t, "withdraw", 1) == withdrawn
        with pytest.raises(ValueError):
            await change(again, t)
        assert (await change(again, t, "attach", 2))["version"] == 3
        assert e.get(t["task_id"]) == t
        assert len(lab_artifacts.timeline(e, "demo", time.time() + 1, 10)) == 3
    finally:
        again.db.close()


@run
async def test_control_session_and_exact_version(e):
    t = await proposal(e)
    app = center.app_for(e)
    url = endpoint(t)
    body = action(t)
    async with paired(e, app, "read") as viewer, paired(e, app, "control") as operator:
        assert (await viewer.post(url, json=body)).status_code == 403
        assert (
            await operator.post(url, json=body, headers={"x-csrf": "wrong"})
        ).status_code == 403
        assert (
            await operator.post(url.replace("demo", "other"), json=body)
        ).status_code == 409
        assert (
            await operator.post(url.replace(t["task_id"], "a" * 32), json=body)
        ).status_code == 409
        for bad in [
            {"proposal": "a" * 64},
            {"reference": "b" * 64},
            {"confirmed": 1},
            {"version": True},
            {"confirmed": False},
            {"action": "approve"},
            {"reviewer": "operator"},
            {"reference": "../file"},
            {"status": "VALIDATED"},
        ]:
            assert (await operator.post(url, json=body | bad)).status_code == 409
        assert (
            await operator.post(
                url,
                headers={"content-type": "application/json"},
                content=json.dumps(body)[:-1] + ',"version":0}',
            )
        ).status_code == 409

        def replace(job):
            e.db.execute(
                "UPDATE jobs SET body=? WHERE id=?", (json.dumps(job), t["task_id"])
            )

        for key in rag_advisor.FIELDS:
            spec = t["rag_spec"] | {key: "Другой текст"}
            altered = t | {"rag_spec": spec}
            changed = rag_advisor.proposal(altered)
            assert changed != body["proposal"]
            replace(altered | {"rag_proposal": changed})
            for digest in (changed, body["proposal"]):
                assert (
                    await operator.post(url, json=body | {"proposal": digest})
                ).status_code == 409
        for bad in [
            {"provider": "kimi"},
            {"history_binding": "b" * 20},
            {"rag_sample": t["rag_sample"] | {"ms": 6001}},
            {"status": "FAILED"},
            {"cleaned": True},
        ]:
            replace(t | bad)
            assert (await operator.post(url, json=body)).status_code == 409
        replace(t)
        assert not e.db.execute("SELECT 1 FROM lab_objects").fetchone()
        monitor = (await operator.get("/api/monitor")).json()["rag_advisor"]
        assert monitor["reports"][0]["proposal"] == body["proposal"]
        assert monitor["cache_replay"]["reference"] == body["reference"]
        assert (await operator.post(url, json=body)).json()["state"] == "ATTACHED"
        assert "rag_advisor" not in (await viewer.get("/api/monitor")).json()
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        assert (await operator.post(url, json=action(t, "inspect"))).status_code == 409
        e.cfg.allowed_projects["demo"].providers = ["codex", "kimi"]
        e.db.execute("UPDATE registry SET archived=1")
        assert (await operator.post(url, json=body)).status_code == 409


@run
async def test_recheck_bytes_and_permissions_after_wait(e):
    t = await proposal(e)
    assert cache_evidence.published()
    with patch.object(cache_evidence, "EXAMPLES", e.cwd), pytest.raises(ValueError):
        await change(e, t)
    with (
        patch.object(e, "emit", side_effect=sqlite3.IntegrityError),
        pytest.raises(sqlite3.IntegrityError),
    ):
        await change(e, t)
    assert not e.db.execute("SELECT 1 FROM lab_objects").fetchone()
    assert not e.db.execute("SELECT 1 FROM lab_history").fetchone()
    other = sqlite3.connect(e.root / "state.sqlite")
    try:
        other.execute("BEGIN IMMEDIATE")
        seen = asyncio.Event()
        from worker import store

        original = store.immediate_writer

        def writer(engine):
            seen.set()
            return original(engine)

        with patch.object(store, "immediate_writer", writer):
            pending = asyncio.create_task(change(e, t))
            await asyncio.wait_for(seen.wait(), 2)
            e.cfg.agent_rag = False
            other.rollback()
            with pytest.raises(ValueError):
                await pending
        assert not e.db.execute("SELECT 1 FROM lab_objects").fetchone()
    finally:
        other.close()
    e.cfg.agent_rag = True
    saved = await change(e, t)
    path = reg.path_for(e.root, reg.scope(e, "demo"), saved["digest"], create=False)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError):
        await change(e, t, "inspect")
    with pytest.raises(ValueError):
        await change(e, t, "withdraw", 1)


@run
async def test_legacy_proposal_requires_explicit_association(e):
    t = await proposal(e)
    e.db.execute(
        "UPDATE events SET sanitized_payload='{}' WHERE event_type='RAG_OPTIMIZATION_READY'"
    )
    with pytest.raises(ValueError):
        await change(e, t)
    old = t.copy()
    old.pop("rag_proposal")
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(old), t["task_id"]))
    assert (await change(e, t, "inspect"))["origin"] == "LEGACY"
    assert (await change(e, t))["state"] == "ATTACHED"
    old["rag_spec"]["rollback"] = "Другой способ отмены"
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(old), t["task_id"]))
    with pytest.raises(ValueError):
        await change(e, t, "inspect")
    updated = old | {"rag_proposal": rag_advisor.proposal(old)}
    assert (await change(e, updated, "inspect"))["state"] == "STALE"


@run
async def test_archive_survives_aging_and_missing_reports(e):
    t = await proposal(e)
    saved = await change(e, t)
    app = center.app_for(e)
    t.update(created=time.time() - 15 * 86400, cleaned=True)
    e.save(t)
    assert not rag_advisor.dashboard(e)["reports"]
    async with paired(e, app, "control") as operator, paired(e, app, "read") as viewer:
        url = "/api/advisor/references"
        assert (await viewer.post(url, json={})).status_code == 403
        assert not (await operator.post(url, json={"project": "different"})).json()[
            "rows"
        ]
        records = (await operator.post(url, json={})).json()
        assert records["rows"] == [
            {
                "task": t["task_id"],
                "title": t["rag_spec"]["title"],
                "project": "demo",
                "proposal": t["rag_proposal"],
            }
        ]
        with (
            patch.object(cache_evidence, "EXAMPLES", e.cwd),
            patch.dict(cache_evidence.PINS, control="b" * 64),
        ):
            state = await change(e, t, "inspect")
            assert state["state"] == "STALE" and not state["available"]
            request = action(t, "withdraw", 1)
            for extra in ({}, {"receipt": "b" * 64}):
                assert (
                    await operator.post(endpoint(t), json=request | extra)
                ).status_code == 409
            undone = (
                await operator.post(
                    endpoint(t), json=request | {"receipt": saved["digest"]}
                )
            ).json()
            assert (
                undone["state"] == "WITHDRAWN"
                and undone["linked_reference"] == saved["reference"]
            )
            assert not (await operator.post(url, json={})).json()["rows"]
        with pytest.raises(ValueError):
            await change(e, t, "attach", 2)


@run
async def test_receipt_rechecked_after_staging(e):
    t = await proposal(e)
    operator = await change(e, t)
    original = reg.put

    def tamper(root, ns, data):
        digest = original(root, ns, data)
        reg.path_for(root, ns, operator["digest"], create=False).write_bytes(
            b"lost old receipt"
        )
        return digest

    with patch.object(reg, "put", tamper), pytest.raises(ValueError):
        await change(e, t, "withdraw", 1)
    assert e.db.execute("SELECT COUNT(*) FROM lab_objects").fetchone()[0] == 1
    assert e.db.execute("SELECT COUNT(*) FROM lab_history").fetchone()[0] == 1


@run
async def test_archive_pages_preserve_exact_job_and_do_not_spend_pilot_budget(e):
    eligible = []
    for _ in range(11):
        # Age each synthetic proposal out of the scheduler's rolling window.
        e.rag_next = 0
        t = await proposal(e)
        assert not t.get("approval")
        await change(e, t)
        eligible.insert(0, t["task_id"])
        t["created"] -= 15 * 86400
        e.save(t)
    assert rag_advisor.dashboard(e)["used"] == 0
    first = refs.archive(e, refs.Archive())
    assert [r["task"] for r in first["rows"]] == eligible[:10]
    second = refs.archive(e, refs.Archive(before=first["before"]))
    assert [r["task"] for r in second["rows"]] == eligible[10:]
    assert second["before"] is None
    await change(e, t, "withdraw", 1)
    assert [r["task"] for r in refs.archive(e, refs.Archive())["rows"]] == eligible[1:]
