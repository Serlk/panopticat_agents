"""Operator recovery on disposable lab queues, without running any training."""

import asyncio
import json
import shutil
from unittest.mock import patch

import pytest

from worker import center
from worker import lab_jobs as jobs
from worker import lab_registry as reg
from worker.engine import Engine

from .test_lab_jobs import queued
from .test_lab_registry import seed
from .test_lease_contention import writer
from .test_monitor_history import paired
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

URL = "/api/lab/demo"
CHECK = URL + "/training-check"
ACK = URL + "/training-receipts"


def plan(e):
    data = seed(e)
    return {
        "dataset": "fixture",
        "version": 1,
        "method": "linear",
        "digest": data["digest"],
        "seed": 42,
        "epochs": 2,
    }


async def prepare(client, inputs):
    response = await client.post(CHECK, json=inputs)
    assert response.status_code == 200
    receipt = response.json()
    return dict(
        inputs,
        action="start",
        confirmed=True,
        guard="receipt-v1",
        request_id=receipt["request_id"],
    ), receipt["previous"]


async def pending(client):
    response = await client.get(URL)
    assert response.status_code == 200
    return response.json()["start_receipts"]["pending"]


@run
async def test_two_windows_survive_lost_commit_response_and_server_restart(e):
    data = plan(e)
    with patch.object(jobs, "can_train", return_value=True):
        app = center.app_for(e)
        async with paired(e, app, "control") as a, paired(e, app, "control") as b:
            first, prev = await prepare(a, data)
            assert prev is None and (await prepare(b, data))[0] == first
            assert not await pending(a)
            with writer(e) as db:
                db.execute("BEGIN IMMEDIATE")
                active = [asyncio.create_task(c.post(URL, json=first)) for c in (a, b)]
                await asyncio.sleep(0.035)
                assert all(not t.done() for t in active)
                db.rollback()
                results = await asyncio.gather(*active)
            assert all(r.status_code == 200 for r in results)
            i = results[0].json()["id"]
            assert results[1].json() == {"id": i}
        # Discard both clients and construct a fresh Engine and Access.
        other = Engine(e.cfg, e.cwd)
        try:
            async with paired(other, center.app_for(other), "control") as client:
                records = await pending(client)
                assert len(records) == 1 and set(records[0]) == {
                    "id",
                    "status",
                    "created",
                }
                assert records[0]["id"] == i
                again, previous = await prepare(client, data)
                assert previous == records[0] and again != first
                assert (await client.post(ACK, json={"id": i})).status_code == 200
                assert (await client.post(ACK, json={"id": i})).status_code == 200
                assert not await pending(client)
                assert (await prepare(client, data))[0] == again
                replies = await asyncio.gather(
                    *(client.post(URL, json=again) for _ in range(2))
                )
                second = replies[0].json()["id"]
                assert replies[1].json() == {"id": second} and second != i
                assert (await client.post(URL, json=first)).json() == {"id": i}
                assert [v["id"] for v in await pending(client)] == [second]
                assert (
                    other.db.execute("SELECT COUNT(*) FROM lab_runs").fetchone()[0] == 2
                )
        finally:
            other.db.close()


@run
async def test_guard_rechecks_after_interleaving_and_transaction_rolls_back(e):
    data = plan(e)
    with patch.object(jobs, "can_train", return_value=True):
        async with paired(e, center.app_for(e), "control") as c:
            first, _ = await prepare(c, data)
            for extra in (
                {"seed": 77},
                {"epochs": 3},
                {"confirmed": False},
                {"guard": "unknown"},
            ):
                assert (await c.post(URL, json=first | extra)).status_code == 409
            e.db.execute(
                """CREATE TRIGGER reject_receipt BEFORE INSERT ON lab_unread_starts BEGIN SELECT RAISE(ABORT, 'no'); END"""
            )
            assert (await c.post(URL, json=first)).status_code == 409
            assert not await pending(c)
            assert not e.db.execute("SELECT 1 FROM lab_runs").fetchone()
            e.db.execute("DROP TRIGGER reject_receipt")
            legacy = jobs.Start(**(first | {"guard": None, "request_id": "f" * 32}))
            i = jobs.launch(e, "demo", legacy)
            stale = await c.post(URL, json=first)
            assert stale.status_code == 409
            assert stale.headers["x-training-admission"] == "stale"
            assert not await pending(c)
            current, prev = await prepare(c, data)
            assert prev["id"] == i
            reg.revoke(e, "demo", "fixture", 1, data["digest"])
            assert (await c.post(CHECK, json=data)).status_code == 409
            assert (await c.post(URL, json=current)).status_code == 409
            assert e.db.execute("SELECT COUNT(*) FROM lab_runs").fetchone()[0] == 1


@run
async def test_receipt_permissions_and_separate_projects(e):
    data = plan(e)
    app = center.app_for(e)
    sibling = e.cwd.parent / "sibling"
    shutil.copytree(e.cwd, sibling)
    e.cfg.allowed_projects["sibling"] = e.cfg.allowed_projects["demo"].model_copy(
        update={"path": str(sibling)}
    )
    e.register(sibling, "sibling")
    with patch.object(jobs, "can_train", return_value=True):
        async with paired(e, app, "control") as c:
            body, _ = await prepare(c, data)
            i = (await c.post(URL, json=body)).json()["id"]
            assert (
                await c.post(ACK.replace("demo", "sibling"), json={"id": i})
            ).status_code == 409
            assert (
                await c.post(CHECK.replace("demo", "sibling"), json=data)
            ).status_code == 409
            assert not (await c.get("/api/lab/sibling")).json()["start_receipts"][
                "pending"
            ]
            for extra in (
                {"request_id": "f" * 32},
                {"confirmed": True},
                {"action": "start"},
            ):
                assert (await c.post(CHECK, json=data | extra)).status_code == 409
            assert (
                await c.post(ACK, json={"id": i, "action": "cancel"})
            ).status_code == 409
            async with paired(e, app, "read") as read:
                for url, params in ((ACK, {"id": i}), (CHECK, data)):
                    assert (await read.post(url, json=params)).status_code == 403
                    assert (
                        await c.post(url, json=params, headers={"x-csrf": "wrong"})
                    ).status_code == 403
            assert [v["id"] for v in await pending(c)] == [i]
            assert jobs.get(e, i)["status"] == "QUEUED"


def test_repeated_schema_migration_and_indexed_legacy_history(e):
    with patch.object(jobs, "can_train", return_value=True):
        i, req = queued(e)
        ns = reg.scope(e, "demo")
        e.db.execute("DROP INDEX lab_start_inputs_v1")
        e.db.execute("DROP TABLE lab_unread_starts")
        with e.transaction():
            e.db.executemany(
                """INSERT INTO lab_runs SELECT printf('%032x',?),scope,project,printf('%032x',?),
            'COMPLETED',created+1,json_set(body,'$.seed',?) FROM lab_runs WHERE id=?""",
                ((n, n, n, i) for n in range(1000, 3000)),
            )
        e.db.executescript(reg.SCHEMA)
        e.db.executescript(reg.SCHEMA)
        params = (ns, reg.encode(req.inputs()).decode())
        explain = [
            r[3]
            for r in e.db.execute("EXPLAIN QUERY PLAN " + jobs.PREVIOUS_START, params)
        ]
        assert any(
            "SEARCH lab_runs USING INDEX lab_start_inputs_v1" in s for s in explain
        ), explain
        assert not any("TEMP B-TREE" in s for s in explain)
        e.db.set_progress_handler(lambda: 1, 1000)
        try:
            assert e.db.execute(jobs.PREVIOUS_START, params).fetchone()["id"] == i
        finally:
            e.db.set_progress_handler(None, 0)
        assert not jobs.unread(e, "demo", ns)["pending"]
        assert jobs.prepare(e, "demo", ns, req)["previous"]["id"] == i
        e.db.execute(
            "UPDATE lab_runs SET body=json_set(body,'$.signature','bad') WHERE id=?",
            (i,),
        )
        with pytest.raises(ValueError, match="inconsistent"):
            jobs.prepare(e, "demo", ns, req)


def test_matching_includes_adapter_and_teacher(e):
    nested = {"id": "tiny", "digest": "e" * 64, "version": 1}
    options = {"teacher": nested, "targets": "offline_logits", "temperature": 1.5}
    body = dict(
        plan(e),
        method="distillation",
        adapter={"base": nested, "distillation": options},
    )

    def key(data):
        args = jobs.TrainingInputs.model_validate(data).inputs()
        return e.db.execute(
            "SELECT " + reg.TRAINING_INPUTS + " FROM (SELECT ? AS body)",
            (json.dumps(args),),
        ).fetchone()[0]

    assert key(body) == key(dict(reversed(list(body.items()))))
    for edit in [
        {"rank": 2},
        {"last_layers": 2},
        {"learning_rate": 0.001},
        {"distillation": options | {"temperature": 1.51}},
        {"base": nested | {"version": 2}},
    ]:
        assert key(body) != key(body | {"adapter": body["adapter"] | edit})


@run
async def test_ack_waiting_for_writer_rechecks_operator(e):
    data = plan(e)
    with patch.object(jobs, "can_train", return_value=True):
        async with paired(e, center.app_for(e), "control") as c:
            first, _ = await prepare(c, data)
            i = (await c.post(URL, json=first)).json()["id"]
            original = center.Access.check
            seen = asyncio.Event()
            sessions = []

            def observe(self, *args, **kwargs):
                session = original(self, *args, **kwargs)
                sessions.append(session)
                seen.set()
                return session

            with writer(e) as db, patch.object(center.Access, "check", new=observe):
                db.execute("BEGIN IMMEDIATE")
                task = asyncio.create_task(c.post(ACK, json={"id": i}))
                await asyncio.wait_for(seen.wait(), 2)
                assert not task.done()
                sessions[0]["expires"] = 0
                db.rollback()
                assert (await asyncio.wait_for(task, 2)).status_code == 401
    assert e.db.execute("SELECT run FROM lab_unread_starts").fetchone()[0] == i


@run
async def test_bounded_unread_and_restored_queue(e):
    from worker import lab_backup

    data = plan(e)
    with patch.object(jobs, "can_train", return_value=True):
        async with paired(e, center.app_for(e), "control") as c:
            for n in range(11):
                body, _ = await prepare(c, data | {"seed": n})
                assert (await c.post(URL, json=body)).status_code == 200
            report = (await c.get(URL)).json()["start_receipts"]
            assert report["more"] and len(report["pending"]) == 10
            for receipt in report["pending"]:
                assert (
                    await c.post(ACK, json={"id": receipt["id"]})
                ).status_code == 200
            remaining = await pending(c)
            assert len(remaining) == 1 and remaining[0] not in report["pending"]
            other = Engine(
                e.cfg.model_copy(
                    update={"workspace_root": str(e.root.parent / "restored")}
                ),
                e.cwd,
            )
            try:
                e.db.backup(other.db)
                lab_backup.restrict_restored(e, other)
                async with paired(other, center.app_for(other), "control") as restored:
                    assert await pending(restored) == [
                        remaining[0] | {"status": "PAUSED"}
                    ]
                    assert (
                        await restored.post(ACK, json={"id": remaining[0]["id"]})
                    ).status_code == 200
                    assert not await pending(restored)
                    assert (
                        other.db.execute(
                            "SELECT COUNT(*) FROM lab_runs WHERE status='PAUSED'"
                        ).fetchone()[0]
                        == 11
                    )
            finally:
                other.db.close()
