"""Reservation reads must work under contention without consulting any device."""

import time
from unittest.mock import patch

from worker import lab_api, strata_lease

from .test_lease_contention import held, writer
from .test_rag_reports import client, pair
from .test_strata_mode import make
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

URL = "/api/lab/demo/nodes"


@run
async def test_reservation_scope(e):
    e.register(e.cwd, "demo")
    async with client(e) as c:
        assert (await c.get(URL)).status_code == 401
        await pair(e, c, "read")
        assert (await c.get(URL)).status_code == 403
        await pair(e, c, "control")
        res = await c.get(URL)
        assert res.status_code == 200 and "no-store" in res.headers["cache-control"]
        assert set(res.json()) == {
            "version",
            "project",
            "local",
            "remote",
            "observed_at",
        }
        assert res.json()["project"] == "demo" and res.json()["version"] == 1
        assert res.json()["local"]["workloads"] == [] and res.json()["remote"] == []
        assert (await c.get(URL.replace("demo", "missing"))).status_code == 409
        assert (await c.post(URL, json={})).status_code in (403, 405)
        with patch.object(e, "archived", return_value=True):
            assert (await c.get(URL)).status_code == 409
        alias = e.root / "alias"
        alias.symlink_to(e.cwd)
        e.db.execute("UPDATE registry SET root=? WHERE id='demo'", (str(alias),))
        assert (await c.get(URL)).status_code == 409


@run
async def test_reservations_read_only_during_retirement(e):
    e.register(e.cwd, "demo")
    node = make(e)
    a = e.providers.adapters["strata"]
    a.node = node
    pool = "pool/" + a.pool
    e.providers.save(pool, state="OPEN", next=time.time() - 1)
    async with client(e) as c:
        await pair(e, c, "control")
        with (
            writer(e) as other,
            patch.object(lab_api, "view", side_effect=AssertionError),
            patch.object(lab_api, "local_sensors", side_effect=AssertionError),
            patch.object(e.providers, "save", side_effect=AssertionError),
            patch.object(a, "probe", side_effect=AssertionError),
        ):
            token = await held(e, other)
            changes = e.db.total_changes
            res = await c.get(URL)
            assert res.status_code == 200 and token not in res.text
            local = res.json()["local"]
            assert not local["training"] and local["npu_reservation"] == "busy"
            assert local["workloads"][0]["state"] == "VERIFYING"
            assert (
                e.db.total_changes == changes
                and e.providers.read(pool)["state"] == "OPEN"
            )


@run
async def test_remote_reservations_scope(e):
    e.register(e.cwd, "demo")
    async with client(e) as c:
        await pair(e, c, "control")
        for pid in ("other", "demo"):
            with strata_lease.Attempt(e, pid, "private-task").own() as owner:
                owner.sending(None)
                res = await c.get(URL)
                assert res.status_code == 200
                assert res.json()["remote"][0]["task_id"] == (
                    "private-task" if pid == "demo" else None
                )
                if pid == "other":
                    assert "private-task" not in res.text
                owner.received()


@run
async def test_slow_report_does_not_advance_strata_breaker(e):
    e.register(e.cwd, "demo")
    a = e.providers.adapters["strata"]
    a.node = make(e)
    pool = "pool/" + a.pool
    assert a.node.admission() == ""
    assert lab_api.nodes(e, "demo")[1]["admission"] == ""
    e.providers.save(pool, state="OPEN", next=time.time() - 1)
    async with client(e) as c:
        await pair(e, c, "control")
        with (
            writer(e) as other,
            patch.object(e.providers, "save", side_effect=AssertionError),
            patch.object(a, "probe", side_effect=AssertionError),
        ):
            other.execute("BEGIN IMMEDIATE")
            report = (await c.get("/api/lab/demo")).json()
            assert report["reservation_feed"] == 1
            assert report["nodes"][1]["admission"] == "PROVIDER_UNAVAILABLE"
            assert e.providers.read(pool)["state"] == "OPEN"
        # Only the scheduler may transition to HALF_OPEN.
        assert e.providers.pool(a)["state"] == "HALF_OPEN"
