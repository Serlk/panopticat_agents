"""Private archive of owner-triggered comparisons, no network or device."""

import json
import time
from unittest.mock import patch

import httpx
import pytest

from worker import lab_artifacts, lab_backup, local_order, memory
from worker import lab_registry as reg
from worker import rag_reports as reports
from worker.center import ORIGIN, app_for

from .test_rag_abstention import encode, sample
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

HISTORY = "/api/index/demo/reports"
COMPARE = "/api/index/demo/compare"


def client(e):
    return httpx.AsyncClient(
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
        transport=httpx.ASGITransport(app=app_for(e)),
    )


async def pair(e, c, role):
    c.cookies.clear()
    invitation = (await c.post("/api/session", json={})).json()
    e.pair({"role": role, "code": invitation["code"]})
    return (await c.post("/api/session", json={})).json()["csrf"]


async def inputs(e):
    return (await sample(e)).model_dump() | {"confirmed": True, "owner_judgments": True}


@host
@run
async def test_history(e):
    params = await inputs(e)
    async with client(e) as c:
        assert (await c.get(HISTORY)).status_code == 401
        await pair(e, c, "read")
        assert (await c.get(HISTORY)).status_code == 403
        token = await pair(e, c, "control")
        assert (
            await c.post(COMPARE, json=params | {"archive": True})
        ).status_code == 403
        c.headers["x-csrf"] = token
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode) as calls,
        ):
            assert (
                await c.post(COMPARE, json=params | {"archive": "true"})
            ).status_code == 409
            assert (await c.post(COMPARE, json=params)).is_success
            assert (await c.get(HISTORY)).json() == {"versions": [], "report": None}
            for version in (1, 2):
                live = (await c.post(COMPARE, json=params | {"archive": True})).json()
                assert live["archive"]["version"] == version
            latest = (await c.get(HISTORY)).json()
            assert (
                latest["versions"] == [2, 1]
                and latest["report"]["arms"] == live["arms"]
            )
            assert latest["report"]["archive"] == live["archive"]
            assert (await c.get(HISTORY + "?version=1")).json()["report"]["archive"][
                "version"
            ] == 1
            assert (await c.get(HISTORY + "?version=3")).status_code == 409
            assert (await c.get("/api/index/other/reports")).status_code == 409
            assert calls.await_count == 3
            history = lab_artifacts.timeline(e, "demo", time.time(), 10)
            assert [
                r["version"] for r in history if r["artifact_id"] == reports.KEY
            ] == [2, 1]
            ns = reg.scope(e, "demo")
            blob = reg.read(e.root, ns, history[0]["digest"])
            for private in [
                "zebraunique",
                "unrelatedcontrol",
                "timing.py",
                "case_digest",
                "ranking_digest",
                "license",
                "source_sha256",
            ]:
                assert private not in blob.decode()
            backup = e.root / "copy"
            backup.mkdir()
            assert (
                lab_backup.verify(e, backup) == 2
                and reg.read(backup, ns, history[0]["digest"]) == blob
            )
            e.cfg.allowed_projects["demo"].exclude.append("private")
            assert (await c.get(HISTORY)).json()["versions"] == []
            assert (await c.get(HISTORY + "?version=2")).status_code == 409
            assert not lab_artifacts.timeline(e, "demo", time.time(), 10)
            e.cfg.allowed_projects["demo"].exclude.pop()
            reg.path_for(e.root, ns, history[0]["digest"]).write_bytes(b"corrupt")
            assert (await c.get(HISTORY)).status_code == 409
            with pytest.raises(ValueError):
                lab_backup.verify(e)


@host
@run
async def test_revalidate_both_directions(e):
    params = await inputs(e) | {"archive": True}
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode),
        ):
            original = memory.bounded_read

            async def revoke(fn, *args):
                value = await original(fn, *args)
                if fn in (reg.put, reg.read):
                    e.cfg.agent_rag = False
                return value

            with patch.object(memory, "bounded_read", side_effect=revoke):
                assert (await c.post(COMPARE, json=params)).status_code == 409
            e.cfg.agent_rag = True
            assert not (await c.get(HISTORY)).json()["versions"]
            assert (await c.post(COMPARE, json=params)).is_success
            with patch.object(memory, "bounded_read", side_effect=revoke):
                assert (await c.get(HISTORY)).status_code == 409
            e.cfg.agent_rag = True
            ns = reg.scope(e, "demo")
            obj = reg.fetch(e, ns, reports.KIND, reports.KEY, 1)
            envelope = json.loads(reg.read(e.root, ns, obj["digest"]))
            envelope["scope"] = "another-project"
            obj["digest"] = reg.put(e.root, ns, reg.encode(envelope))
            e.db.execute(
                "UPDATE lab_objects SET body=?,digest=? WHERE kind=?",
                (reg.encode(obj).decode(), obj["digest"], reports.KIND),
            )
            assert (await c.get(HISTORY)).status_code == 409


@host
@run
async def test_archive_inflight(e):
    import asyncio

    from fastapi import Request

    params = await inputs(e) | {"archive": True}
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        started = asyncio.Event()
        end = asyncio.Event()
        original = memory.bounded_read

        async def hold(fn, *args):
            value = await original(fn, *args)
            if fn is reg.put:
                started.set()
                await end.wait()
            return value

        async def disconnected(_request):
            return started.is_set() and end.is_set()

        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode) as calls,
            patch.object(memory, "bounded_read", side_effect=hold),
            patch.object(Request, "is_disconnected", disconnected),
        ):
            job = asyncio.create_task(c.post(COMPARE, json=params))
            try:
                await asyncio.wait_for(started.wait(), 5)
                assert (await c.post(COMPARE, json=params)).status_code == 409
                assert calls.await_count == 1 and e.rag_comparing
            finally:
                end.set()
            assert (await job).status_code == 409
            assert not e.rag_comparing
            assert not (await c.get(HISTORY)).json()["versions"]


@host
@run
async def test_changed_vectors_before_register(e):
    params = await inputs(e) | {"archive": True}
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        original = memory.bounded_read

        async def change(fn, *args):
            value = await original(fn, *args)
            if fn is reg.put:
                e.db.execute("UPDATE rag_units SET vector=X'' WHERE path='timing.py'")
            return value

        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode),
            patch.object(memory, "bounded_read", side_effect=change),
        ):
            assert (await c.post(COMPARE, json=params)).status_code == 409
            assert not (await c.get(HISTORY)).json()["versions"]


@host
@run
async def test_last_write_before_register(e):
    from fastapi import Request

    params = await inputs(e) | {"archive": True}
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")

        async def changed(_request):
            if (e.root / "lab-blobs").is_dir():
                e.db.execute("UPDATE rag_units SET vector=X'' WHERE path='timing.py'")
            return False

        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode),
            patch.object(Request, "is_disconnected", changed),
        ):
            assert (await c.post(COMPARE, json=params)).status_code == 409
            assert not (await c.get(HISTORY)).json()["versions"]
