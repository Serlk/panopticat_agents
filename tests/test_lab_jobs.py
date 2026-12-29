"""Small synthetic arithmetic smoke tests only, isolated from production."""

import asyncio
import json
from unittest.mock import patch

import pytest

from worker import lab_jobs as lab
from worker import lab_registry as reg
from worker import runtime
from worker.engine import Engine

from .test_lab_registry import seed
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def queued(e, **params):
    data = seed(e)
    request = lab.Start.model_validate(
        {
            "action": "start",
            "dataset": data["id"],
            "version": data["version"],
            "digest": data["digest"],
            "method": "linear",
            "epochs": 2,
            "seed": 5,
            "confirmed": True,
            "request_id": "1" * 32,
        }
        | params
    )
    i = lab.launch(e, "demo", request)
    assert i == lab.launch(e, "demo", request)
    return i, request


def change(e, i, action):
    lab.control(e, "demo", lab.Control(id=i, action=action))


@host
@run
async def test_offline(e):
    i, req = queued(e)
    e.cfg.allowed_projects = {}
    e.daemon = True
    with patch.object(e.providers, "choose", side_effect=AssertionError):
        e.start(i)
        await e.live[i]
    t = lab.get(e, i)
    assert t["status"] == "COMPLETED", t["reason"]
    assert t["epoch"] == 2 and t["metrics"]["loss"] >= 0
    assert len(t["history"]) == 2 and t["history"][0]["ram_mb"] > 0
    model = reg.fetch(e, t["scope"], "model", i, 1)
    assert model["status"] == "CANDIDATE"
    assert (
        len(json.loads(reg.read(e.root, t["scope"], model["digest"]))["weights"]) == 2
    )
    assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()
    assert not e.db.execute("SELECT 1 FROM units").fetchone()
    assert not e.all()
    with pytest.raises(ValueError):
        e.apply(i, model["digest"])
    with pytest.raises(ValueError):
        lab.launch(e, "demo", req.model_copy(update={"epochs": 8}))


@host
@run
async def test_checkpoint(e):
    i, _req = queued(e)
    old = lab.epoch

    async def pause(*args):
        # The epoch has run, and its checkpoint has not yet been published.
        result = await old(*args)
        change(e, i, "pause")
        return result

    with patch.object(lab, "epoch", side_effect=pause):
        await e.schedule(i)
    t = lab.get(e, i)
    assert t["status"] == "PAUSED" and t["epoch"] == 1
    other = Engine(e.cfg, e.cwd)
    change(other, i, "resume")
    reg.path_for(e.root, t["scope"], t["checkpoint"]).write_bytes(b"tamper")
    await other.schedule(i)
    assert lab.get(other, i)["status"] == "FAILED"
    assert not reg.entries(other, t["scope"], "model")


@run
async def test_revoked(e):
    with patch.object(lab, "can_train", return_value=True):
        i, req = queued(e)
    reg.revoke(e, "demo", req.dataset, req.version, req.digest)
    with patch.object(runtime, "run") as invoke:
        await e.schedule(i)
        invoke.assert_not_awaited()
    assert lab.get(e, i)["status"] == "FAILED"


@run
async def test_cancel_reconcile(e):
    with patch.object(lab, "can_train", return_value=True):
        i, _ = queued(e)
    with e.lock("capacity"):
        await e.schedule(i)
    assert lab.get(e, i)["status"] == "WAITING_FOR_RESOURCES"
    change(e, i, "pause")
    change(e, i, "resume")
    t = lab.get(e, i)
    lab.save(e, t, "RUNNING")
    e.db.execute("INSERT INTO lab_leases VALUES('local-cpu',?,1,1)", (i,))
    e.db.execute("INSERT INTO units VALUES('fake',?,1)", (i,))
    with pytest.raises(ValueError):
        lab.reconcile(e)
    e.db.execute("DELETE FROM units")
    lab.reconcile(e)
    assert lab.get(e, i)["status"] == "PAUSED"
    change(e, i, "cancel")
    assert lab.get(e, i)["status"] == "CANCELLED"
    with pytest.raises(ValueError):
        change(e, i, "resume")


@run
async def test_crash(e):
    with patch.object(lab, "can_train", return_value=True):
        i, _ = queued(e)
    with patch.object(runtime, "run", side_effect=MemoryError):
        await e.schedule(i)
    assert lab.get(e, i)["reason"] == "memory_or_kill"
    assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()


@run
async def test_authentication(e):
    import httpx

    from worker.center import ORIGIN, app_for

    with patch.object(lab, "can_train", return_value=True):
        i, req = queued(e)
        app = app_for(e)
        url = "/api/lab/demo"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN
        ) as c:
            assert (await c.get(url)).status_code == 401
            c.headers["origin"] = ORIGIN
            for role in ["read", "control"]:
                c.cookies.clear()
                regdata = (await c.post("/api/session", json={})).json()
                e.pair({"code": regdata["code"], "role": role})
                response = await c.get(url)
                assert (await c.post(url, json=req.model_dump())).status_code == 403
                if role == "read":
                    assert response.status_code == 403
                    assert not any(
                        r["event_type"].startswith("LAB_")
                        for r in (await c.get("/api/monitor")).json()["events"]
                    )
                    continue
                assert (
                    len(response.json()["datasets"]) == 1
                    and response.json()["jobs"][0]["id"] == i
                )
                assert (
                    "fixture1" not in response.text and str(e.root) not in response.text
                )
                c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                    "csrf"
                ]
                assert (await c.post(url, json=req.model_dump())).json()["id"] == i
                for extra in (
                    {"confirmed": False},
                    {"node": "strata"},
                    {"action": "approve"},
                    {"path": "../fake"},
                ):
                    assert (
                        await c.post(url, json=req.model_dump() | extra)
                    ).status_code == 409
                assert (
                    await c.post("/api/lab/foreign", json={"action": "cancel", "id": i})
                ).status_code == 409
                assert (
                    await c.post(url, json={"action": "cancel", "id": i})
                ).status_code == 200
                assert (await c.get(url)).json()["jobs"][0]["status"] == "CANCELLED"


@host
@run
async def test_resume_and_backup(e):
    from worker import lab_backup

    i, _ = queued(e)
    old = lab.epoch

    async def pause(*args):
        # The epoch has run, and its checkpoint has not yet been published.
        result = await old(*args)
        change(e, i, "pause")
        return result

    with patch.object(lab, "epoch", side_effect=pause):
        await e.schedule(i)
    assert lab.get(e, i)["epoch"] == 1
    change(e, i, "resume")
    await e.schedule(i)
    t = lab.get(e, i)
    assert t["status"] == "COMPLETED" and len(t["history"]) == 2
    dest = e.root.parent / "backup"
    dest.mkdir(mode=0o700)
    assert lab_backup.verify(e, dest) == 3
    assert reg.read(dest, t["scope"], t["checkpoint"])
    reg.path_for(e.root, t["scope"], t["digest"]).write_bytes(b"invalid")
    with pytest.raises(ValueError):
        lab_backup.verify(e)


@run
async def test_profile_bounds(e):
    from .test_profiles import put

    put(
        e,
        kind="infrastructure",
        text="task_timeout_seconds=8\n[resources]\nmemory_mb=320\ncpu_percent=25",
    )
    with patch.object(lab, "can_train", return_value=True):
        i, _ = queued(e)
    t = lab.get(e, i)
    assert t["profile"]["safe"]
    with patch.object(runtime, "run", return_value=(71, b"", b"")) as runner:
        await e.schedule(i)
    cfg = runner.await_args.args[0]
    assert (
        cfg.resource_limits.memory_mb == 320 and cfg.resource_limits.cpu_percent == 25
    )
    assert runner.await_args.args[4] == 8


def test_restore_never_reinstates_grants(e):
    from worker import lab_backup

    with patch.object(lab, "can_train", return_value=True):
        i, req = queued(e)
    other = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "recovered")}),
        e.cwd,
    )
    e.db.backup(other.db)
    reg.revoke(e, "demo", req.dataset, req.version, req.digest)
    lab_backup.restrict_restored(e, other)
    assert lab.get(other, i)["status"] == "PAUSED"
    with pytest.raises(ValueError):
        change(other, i, "resume")
    assert (
        reg.fetch(other, reg.scope(other, "demo"), "dataset", "fixture", 1)["status"]
        == "REVOKED"
    )
    other.db.close()


@run
async def test_orphan_lease_requires_proof(e):
    from unittest.mock import AsyncMock

    with patch.object(lab, "can_train", return_value=True):
        i, _ = queued(e)
    e.db.execute("INSERT INTO lab_leases VALUES('local-cpu',?,1,1)", (i,))
    e.db.execute(
        "INSERT INTO units VALUES(?,?,1)", ("kimi-worker-" + "a" * 32 + ".service", i)
    )
    with patch.object(
        asyncio, "create_subprocess_exec", new_callable=AsyncMock
    ) as call:
        proc = call.return_value
        proc.returncode = 0
        proc.communicate.side_effect = [
            (b"active", b""),
            (b"", b""),
            (b"inactive", b""),
        ]
        for _ in range(2):
            await lab.check_orphan(e)
            assert e.db.execute("SELECT 1 FROM lab_leases").fetchone()
        await lab.check_orphan(e)
        assert not e.db.execute("SELECT 1 FROM lab_leases").fetchone()


@host
@run
async def test_numeric_ranking(e):
    from .test_lab_registry import manifest

    e.register(e.cwd, "demo")
    raw = b"\n".join(
        reg.encode({"split": s, "group": s, "x": [i * 2 + j], "y": j})
        for i, s in enumerate(("train", "validation", "test"))
        for j in range(2)
    )
    data = reg.ingest(e, manifest(raw, method="rerank"), raw)
    assert data["train"]
    req = lab.Start(
        action="start",
        dataset="fixture",
        version=1,
        digest=data["digest"],
        method="rerank",
        epochs=1,
        seed=5,
        confirmed=True,
        request_id="d" * 32,
    )
    i = lab.launch(e, "demo", req)
    await e.schedule(i)
    assert lab.get(e, i)["status"] == "COMPLETED"
    assert 0 < lab.get(e, i)["metrics"]["ndcg_at_5"] <= 1
    bad = raw.rsplit(b"\n", 1)[0]
    assert (
        reg.ingest(e, manifest(bad, method="rerank", version=2), bad)["status"]
        == "QUARANTINED"
    )


@run
async def test_admission_refusal_does_not_cover_post_commit_errors(e):
    from worker.center import app_for
    from worker.store import WriterBusy

    from .test_monitor_history import paired

    url = "/api/lab/demo"
    header = "x-training-admission"
    with patch.object(lab, "can_train", return_value=True):
        _, req = queued(e)
        body = req.model_dump() | {"request_id": "2" * 32}
        async with paired(e, app_for(e), "control") as c:
            for exc, status in [(ValueError("full"), 409), (WriterBusy(), 503)]:
                with patch.object(lab, "check_capacity", side_effect=exc):
                    denied = await c.post(url, json=body)
                assert denied.status_code == status
                assert denied.headers[header] == "refused"
                assert e.db.execute("SELECT COUNT(*) FROM lab_runs").fetchone()[0] == 1

            for n, (exc, status) in enumerate(
                [(ValueError("late"), 409), (WriterBusy(), 503)], start=2
            ):
                body["request_id"] = str(n) * 32
                with patch.object(lab, "_dispatch", side_effect=exc):
                    lost = await c.post(url, json=body)
                assert lost.status_code == status and header not in lost.headers
                job = e.db.execute(
                    "SELECT id FROM lab_runs WHERE request=?", (body["request_id"],)
                ).fetchone()[0]
                retry = await c.post(url, json=body)
                assert retry.status_code == 200 and retry.json() == {"id": job}
                assert e.db.execute("SELECT COUNT(*) FROM lab_runs").fetchone()[0] == n
