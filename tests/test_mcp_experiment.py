"""Synthetic operator proposals. No provider, device or live database."""

import asyncio
import json
import sqlite3
from unittest.mock import patch

import pytest

from worker import center, lab_backup, lab_capacity
from worker import lab_registry as reg
from worker import mcp_experiment as trial
from worker.engine import Engine
from worker.policy import ROOT

from . import registered_pilot as runner
from .test_monitor_history import paired
from .test_rag_reference import proposal
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def payload(t, action="inspect", backend="cpu", **kw):
    d = {"action": action, "backend": backend, "proposal": t["rag_proposal"]}
    if action != "inspect":
        d.update(confirmed=True, protocol=reg.sha(reg.encode(trial.protocol(backend))))
    return d | kw


async def call(e, t, action="inspect", backend="cpu", **kw):
    return await trial.execute(
        e,
        "demo",
        t["task_id"],
        trial.Action(**payload(t, action, backend, **kw)),
        lambda: None,
    )


def recorded():
    # Deliberately replay a fixture in unit tests only. No import operation exists.
    return json.loads((ROOT / "docs/examples/mcp-cache-serial-cpu.json").read_bytes())


@run
async def test_http_operator_only_no_upload_or_execution(e):
    t = await proposal(e)
    app = center.app_for(e)
    url = f"/api/advisor/demo/{t['task_id']}/experiment"
    body = payload(t, "register")
    async with paired(e, app, "read") as viewer, paired(e, app, "control") as c:
        assert (await viewer.post(url, json=body)).status_code == 403
        assert (
            await c.post(url, json=body, headers={"x-csrf": "wrong"})
        ).status_code == 403
        assert (
            await c.post(url.replace("demo", "other"), json=body)
        ).status_code == 409
        for bad in [
            {"action": "run"},
            {"action": "approve"},
            {"action": "record"},
            {"report": recorded()},
            {"proposal": "1" * 64},
            {"backend": "npu"},
            {"confirmed": False},
            {"confirmed": 1},
            {"protocol": "f" * 64},
        ]:
            assert (await c.post(url, json=body | bad)).status_code == 409
        assert (await call(e, t))["state"] == "NONE"
        ready = (await c.post(url, json=body)).json()
        assert ready["state"] == "READY" and ready["settings"]["calls"] == 980
        assert (await c.post(url, json=body)).json() == ready
        assert (await call(e, t, backend="npu"))["state"] == "NONE"
        assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()
        assert (await c.post(url, json=body | {"action": "cancel"})).status_code == 409
        cancel = body | {"action": "cancel", "receipt": ready["receipt"]}
        assert (await c.post(url, json=cancel)).json()["state"] == "CANCELLED"
        assert (await c.post(url, json=cancel)).json()["state"] == "CANCELLED"
        assert (await c.post(url, json=body)).status_code == 409
    assert e.get(t["task_id"]) == t


@run
async def test_claim_visible_before_measurement_single_use_and_recount(e):
    t = await proposal(e)
    ready = await call(e, t, "register")
    started, finish = asyncio.Event(), asyncio.Event()
    calls = []
    peer = Engine(e.cfg, e.cwd, existing=True)

    async def once(identity):
        calls.append(identity)
        assert (await call(peer, t))["state"] == "STARTED"
        started.set()
        await finish.wait()
        return recorded()

    def attempt(client):
        return runner.run(
            client, t["task_id"], "cpu", ready["receipt"], once, lambda: None
        )

    try:
        job = asyncio.create_task(attempt(e))
        done, _ = await asyncio.wait([job], timeout=0.2)
        if done:
            await job
        await started.wait()
        with pytest.raises(ValueError, match="busy"):
            await attempt(peer)
        with pytest.raises(ValueError):
            await call(peer, t, "cancel", receipt=ready["receipt"])
        finish.set()
        obj = await job
        assert obj["status"] == "RECORDED" and await attempt(peer) == obj
        report = await call(peer, t)
        assert [x["status"] for x in report["events"]] == [
            "READY",
            "STARTED",
            "RECORDED",
        ]
        assert report["decision"]["decision"] == "KEEP_CAPACITY"
        assert len(calls) == 1 and t["rag_spec"]["title"] not in json.dumps(
            obj, ensure_ascii=False
        )
        assert lab_backup.verify(peer) >= 3
        assert e.get(t["task_id"]) == t
        e.db.execute(
            "UPDATE lab_objects SET body=json_set(body,'$.decision.warm_hits',300) WHERE kind='mcp_trial_cpu' AND version=3"
        )
        with pytest.raises(ValueError):
            await call(peer, t)
    finally:
        finish.set()
        peer.db.close()


@run
async def test_claim_crash_restart_and_rollback(e):
    t = await proposal(e)
    ready = await call(e, t, "register")
    args = t["task_id"], "cpu", ready["receipt"]
    bound, _, before, chain = runner.capture(e, *args)
    obj = trial.prepare(e.root, bound, "cpu", chain, "STARTED")
    e.db.execute("""CREATE TEMP TRIGGER fail BEFORE INSERT ON lab_history
                    BEGIN SELECT RAISE(ABORT,'no space'); END""")
    with pytest.raises(sqlite3.IntegrityError), e.transaction():
        trial.append(e, bound, "cpu", before, obj)
    assert (await call(e, t))["state"] == "READY"
    e.db.execute("DROP TRIGGER fail")
    with e.transaction():
        trial.append(e, bound, "cpu", before, obj)
    again = Engine(e.cfg, e.cwd, existing=True)
    try:
        for _ in range(2):
            with pytest.raises(ValueError):
                await runner.run(
                    again, *args, lambda _: pytest.fail("restarted"), lambda: None
                )
        assert (await call(again, t))["state"] == "INTERRUPTED"
    finally:
        again.db.close()


@run
async def test_stale_plan_capacity_and_grant_checks(e):
    t = await proposal(e)
    ready = await call(e, t, "register")

    async def attempt():
        await runner.run(
            e,
            t["task_id"],
            "cpu",
            ready["receipt"],
            lambda _: pytest.fail("ineligible"),
            lambda: None,
        )

    lab_capacity.configure(e, "GAMING", False)
    with pytest.raises(ValueError):
        await attempt()
    lab_capacity.configure(e, "DEVELOPMENT", False)
    with (
        patch.object(
            trial, "protocol", return_value=ready["settings"] | {"calls": 999}
        ),
        pytest.raises(ValueError),
    ):
        await attempt()
    assert (await call(e, t))["state"] == "READY"
    e.cfg.allowed_projects["demo"].providers = []
    with pytest.raises(ValueError):
        await attempt()
    with pytest.raises(ValueError):
        await call(e, t)


@run
async def test_restore_cannot_rearm_or_retag(e):
    t = await proposal(e)
    ready = await call(e, t, "register")
    # Apply the real restrictions inside one disposable registry.
    lab_backup.restrict_restored(e, e)
    assert (await call(e, t))["state"] == "HISTORICAL"
    with pytest.raises(ValueError):
        await runner.run(
            e,
            t["task_id"],
            "cpu",
            ready["receipt"],
            lambda _: pytest.fail("restored"),
            lambda: None,
        )
    with pytest.raises(ValueError):
        await call(e, t, "register")


@run
async def test_failed_or_changed_measurement_never_becomes_evidence(e):
    t = await proposal(e)
    ready = await call(e, t, "register")

    async def bad(_):
        result = recorded()
        result["pairs"][0]["warm"]["raw_query"] = "must not persist"
        return result

    with pytest.raises(ValueError):
        await runner.run(e, t["task_id"], "cpu", ready["receipt"], bad, lambda: None)
    assert (await call(e, t))["state"] == "INTERRUPTED"
    assert not e.db.execute(
        "SELECT 1 FROM lab_objects WHERE body LIKE '%must not persist%'"
    ).fetchone()
    with pytest.raises(ValueError):
        trial.recount(recorded(), trial.protocol("npu"))


@run
async def test_real_owner_death_does_not_repeat(e):
    import os
    import subprocess
    import sys

    from .mcp_experiment_pilot import temporary_config

    t = await proposal(e)
    ready = await call(e, t, "register")
    home = e.root.parent
    temporary_config(home, e)
    # A missing receipt is not permission to remeasure. Lose the real process
    # immediately after STARTED and before the first measurement.
    program = """
import asyncio,os,sys
from tests.registered_pilot import open_existing,run
async def stop(identity):
    os._exit(47)
e=open_existing(sys.argv[1])
asyncio.run(run(e,sys.argv[1],"cpu",sys.argv[2],stop,lambda:None))
"""
    p = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-c",
        program,
        t["task_id"],
        ready["receipt"],
        cwd=ROOT,
        env={"HOME": str(home), "PATH": os.defpath, "TEST_ISOLATION": "1"},
        stdout=subprocess.DEVNULL,
    )
    assert await p.wait() == 47
    assert (
        e.db.execute("SELECT kind FROM lab_workloads WHERE lane='slot-0'").fetchone()[0]
        == "BENCHMARK"
    )
    assert (await call(e, t))["state"] == "STARTED"
    with pytest.raises(ValueError, match="interrupted"):
        await runner.run(
            e,
            t["task_id"],
            "cpu",
            ready["receipt"],
            lambda _: pytest.fail("restarted"),
            lambda: None,
        )
    assert (await call(e, t))["state"] == "INTERRUPTED"
    assert not e.db.execute("SELECT 1 FROM lab_workloads").fetchone()


@run
async def test_revocation_during_measurement_does_not_publish(e):
    t = await proposal(e)
    ready = await call(e, t, "register")

    async def revoke(_):
        e.cfg.allowed_projects["demo"].providers = []
        return recorded()

    with pytest.raises(ValueError):
        await runner.run(e, t["task_id"], "cpu", ready["receipt"], revoke, lambda: None)
    assert not e.db.execute(
        "SELECT 1 FROM lab_objects WHERE kind='mcp_trial_cpu' AND version=3"
    ).fetchone()
    e.cfg.allowed_projects["demo"].providers = ["codex", "kimi"]
    with pytest.raises(ValueError, match="interrupted"):
        await runner.run(e, t["task_id"], "cpu", ready["receipt"], revoke, lambda: None)
    assert (await call(e, t))["state"] == "INTERRUPTED"


@run
async def test_device_missing_does_not_spend_or_prevent_recovery(e):
    t = await proposal(e)
    plan = await call(e, t, "register", "npu")
    args = t["task_id"], "npu", plan["receipt"]
    e.cfg.local_order = False

    def forbidden(*_):
        pytest.fail("device invocation")

    with pytest.raises(ValueError, match="device unavailable"):
        await runner.run(e, *args, forbidden, lambda: None)
    assert (await call(e, t, backend="npu"))["state"] == "READY"
    bound, _, before, chain = runner.capture(e, *args)
    obj = trial.prepare(e.root, bound, "npu", chain, "STARTED")
    with e.transaction():
        trial.append(e, bound, "npu", before, obj)
    with pytest.raises(ValueError, match="interrupted"):
        await runner.run(e, *args, forbidden, lambda: None)
    assert (await call(e, t, backend="npu"))["state"] == "INTERRUPTED"


@run
async def test_no_result_on_unconfirmed_cleanup_or_lost_claim(e):
    t = await proposal(e)
    ready = await call(e, t, "register")
    args = t["task_id"], "cpu", ready["receipt"]

    async def once(_):
        return recorded()

    async def lost(engine, owner):
        assert not engine.db.execute(
            "SELECT 1 FROM lab_workloads WHERE owner=?", (owner,)
        ).fetchone()
        assert (await call(engine, t))["state"] == "STARTED"
        raise ValueError("unconfirmed retirement")

    with (
        patch.object(runner.lab_workloads, "confirm_cpu", lost),
        pytest.raises(ValueError, match="retirement"),
    ):
        await runner.run(e, *args, once, lambda: None)
    assert (await call(e, t))["state"] == "INTERRUPTED"
    e.db.execute("DELETE FROM lab_objects WHERE kind='mcp_trial_cpu' AND version>1")
    with pytest.raises(ValueError, match="ledger"):
        await runner.run(e, *args, lambda _: pytest.fail("rearmed"), lambda: None)


@run
async def test_no_evidence_after_missing_protocol_or_changed_spec(e):
    t = await proposal(e)
    ready = await call(e, t, "register")
    args = t["task_id"], "cpu", ready["receipt"]

    async def corrupt(_):
        reg.path_for(
            e.root, reg.scope(e, "demo"), ready["receipt"], create=False
        ).write_bytes(b"corrupt")
        return recorded()

    with pytest.raises(ValueError):
        await runner.run(e, *args, corrupt, lambda: None)
    assert not e.db.execute("SELECT 1 FROM lab_objects WHERE version=3").fetchone()
    e.db.execute(
        "UPDATE jobs SET body=json_set(body,'$.rag_spec.title','changed') WHERE id=?",
        (t["task_id"],),
    )
    with pytest.raises(ValueError):
        await call(e, t, "register", "npu")


@run
async def test_no_registration_when_completion_was_unsealed(e):
    t = await proposal(e)
    e.db.execute(
        "UPDATE events SET sanitized_payload='{}' WHERE event_type='RAG_OPTIMIZATION_READY'"
    )
    e.db.execute(
        "UPDATE jobs SET body=json_remove(body,'$.rag_proposal') WHERE id=?",
        (t["task_id"],),
    )
    with pytest.raises(ValueError, match="unsealed"):
        await call(e, t, "register")


@run
async def test_atomic_idle_admission_does_not_evict_another_owner(e):
    from worker import lab_workloads

    t = await proposal(e)
    plan = await call(e, t, "register")
    load = lab_workloads.claim(e, "slot-1", "CPU", "WORKSPACE", "peer")
    try:
        # Simulate another CPU job entering after the cheap eligibility check.
        with (
            patch.object(
                lab_capacity, "blocked", side_effect=[None, "reserved"]
            ) as admission,
            pytest.raises(lab_workloads.Busy),
        ):
            await runner.run(
                e,
                t["task_id"],
                "cpu",
                plan["receipt"],
                lambda _: pytest.fail("busy"),
                lambda: None,
            )
        assert admission.call_count == 2
        assert (await call(e, t))["state"] == "READY"
        assert e.db.execute("SELECT token FROM lab_workloads").fetchone()[0] == load
    finally:
        lab_workloads.release(e, load)
