"""Two disposable schedulers, real private sockets. No command on a real node."""

import asyncio
from unittest.mock import patch

import pytest

from worker import lab_backup
from worker import strata_bridge as bridge
from worker import strata_fence as fence
from worker import strata_lease as lease
from worker import strata_mode as sm
from worker.runtime import Failure
from worker.store import Store

from .test_strata_mode import change, make, status
from .test_strata_mode_recovery import pressure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def test_exclusion_and_replay(tmp_path):
    gate = fence.Fence.provision(tmp_path / "gate")
    state = gate.status("1" * 32)
    ticket = state["generation"]
    op = "b" * 32

    def claim(action):
        fence.Fence(gate.root).reserve(state["node"], ticket, op, "ai", action)

    claim("hold")
    assert not gate.status(op)["idle"]
    for fn in (gate.begin, gate.complete):
        with pytest.raises(ValueError):
            fn(ticket)
    claim("start")
    for step in ("start", "releasing", "release", "hold"):
        with pytest.raises(ValueError):
            claim(step)
    claim("finish")
    receipt = gate.status(op)
    assert fence.reserved(receipt, state["node"], op)
    assert not fence.reserved(receipt, state["node"], "c" * 32)
    assert ticket not in str(receipt)
    claim("releasing")
    claim("release")
    with pytest.raises(ValueError):
        claim("hold")
    state = gate.status(op)
    assert state["generation"] != ticket
    ticket = state["generation"]
    gate.begin(ticket)
    with pytest.raises(ValueError):
        claim("hold")


@run
async def test_two_schedulers(e):
    tmp_path = e.root
    import tempfile
    from contextlib import AsyncExitStack

    node = make(e)
    gate = fence.Fence.provision(tmp_path / "gate")
    cfg = e.cfg
    cfg.strata.admission_bridge = True
    peer = cfg.strata.fence_node_id = gate.status("0" * 32)["node"]
    node.gate = sm.Admission(True, peer)
    second = Store(cfg.model_copy(update={"workspace_root": tmp_path / "other"}))
    calls = []

    async def fake(action):
        if action != "status":
            calls.append(action)
            assert all(lease.held(db) for db in (e, second))
            with pytest.raises(Failure), lease.Attempt(e, "demo", None).own():
                pytest.fail("acquired")
            assert not gate.status("a" * 32)["idle"]
            with pytest.raises(ValueError):
                lab_backup.require_idle(second)
        return status(mode="gaming", manual=True, loaded=False) if calls else status()

    with tempfile.TemporaryDirectory() as d:
        from pathlib import Path

        root = Path(d)
        node.gate.path = root / "main"
        async with AsyncExitStack() as stack:
            for name, db in zip(bridge.ROLES, (e, second), strict=True):
                await stack.enter_async_context(
                    await bridge.listen(root / name, bridge.Participant(db, name))
                )
            coord = bridge.Coordinator(gate, root / "laptop", root / "node")
            await stack.enter_async_context(await bridge.listen(node.gate.path, coord))
            with patch.object(sm, "command", side_effect=fake):
                ingress = gate.status("1" * 32)["generation"]
                gate.begin(ingress)
                node.submit(change(letter="9"))
                await node.running
                assert not node.blocked and node.op["state"] == "REFUSED" and not calls
                gate.complete(ingress)
                second.db.execute(
                    "INSERT INTO remote_inference VALUES('strata','remote',NULL,NULL,'READY',0,0,NULL,NULL)"
                )
                node.last_request = -10
                node.submit(change(letter="8"))
                await node.running
                assert not node.blocked and node.op["state"] == "REFUSED" and not calls
                assert (
                    not lease.held(e)
                    and not lease.held(second)
                    and gate.status("a" * 32)["idle"]
                )
                assert lease.release(second, "remote", "READY")
                node.last_request = -10
                node.submit(change())
                await node.running
                assert calls == ["gaming"] and node.op["state"] == "COMPLETED", node.op
                for role in (*bridge.ROLES, "coordinator"):
                    for action in ("hold", "switch", "check"):
                        with pytest.raises((Failure, ValueError)):
                            await bridge.rpc(
                                node.gate.path
                                if role == "coordinator"
                                else root / role,
                                role,
                                peer,
                                "a" * 32,
                                "gaming",
                                action,
                                node.gate.ticket,
                            )
                assert not lease.held(e) and not lease.held(second)
                assert gate.status("b" * 32)["idle"]
                assert calls == ["gaming"]
                op = "2" * 32
                # A short competing write must not stall the socket loop or
                # abandon this generation in RELEASING.
                competitor = Store(cfg, existing=True)
                observed = asyncio.Event()

                def trace(sql):
                    if sql == "BEGIN IMMEDIATE":
                        observed.set()

                e.db.set_trace_callback(trace)
                try:
                    with competitor.transaction():
                        holding = asyncio.create_task(node.gate.exchange("hold", op))
                        await asyncio.wait_for(observed.wait(), 1)
                        await asyncio.sleep(0.01)
                        assert not holding.done()
                    await asyncio.wait_for(holding, 1)
                finally:
                    e.db.set_trace_callback(None)
                    competitor.db.close()
                assert lease.held(e) and lease.held(second)
                with pytest.raises(sm.Refused):
                    await node.gate.exchange("check", "3" * 32)
                await node.gate.exchange("release", op)
                assert not lease.held(e)
                await node.gate.exchange("hold", "3" * 32)
                with (
                    patch.object(
                        sm, "command", side_effect=[status(), sm.Refused("timeout")]
                    ),
                    pytest.raises(sm.Refused),
                ):
                    await node.gate.exchange("switch", "3" * 32)
                with pytest.raises(sm.Refused):
                    await node.gate.exchange("release", "3" * 32)
                assert (
                    lease.held(e) and lease.held(second) and not gate.status(op)["idle"]
                )
                with (
                    patch.object(sm, "command", return_value=status()),
                    pytest.raises(ValueError),
                ):
                    await bridge.reconcile(coord, "3" * 32)
                with patch.object(
                    sm,
                    "command",
                    return_value=status(
                        mode="gaming", manual=True, loaded=False, service="inactive"
                    ),
                ):
                    with pytest.raises(ValueError):
                        await bridge.reconcile(coord, "4" * 32)
                    await bridge.reconcile(coord, "3" * 32)
                    assert not lease.held(e) and not lease.held(second)
                # A switch ran, but SQLite cannot commit VERIFY. Both real
                # participants and the ingress must stay latched until reconciliation.
                node.last_request = -10
                with pressure(e, "VERIFY"):
                    node.submit(change(letter="5"))
                    await node.running
                assert calls == ["gaming", "gaming"]
                assert node.op["state"] == "UNCERTAIN" and node.blocked
                assert lease.held(e) and lease.held(second)
                assert not gate.status("5" * 32)["idle"]
                assert (
                    node.submit(change(letter="5")) == node.op and node.running is None
                )
                with patch.object(
                    sm,
                    "command",
                    return_value=status(
                        mode="gaming", manual=True, loaded=False, service="inactive"
                    ),
                ):
                    with pytest.raises(ValueError):
                        await bridge.clear_local(e, node.gate.path, "5" * 32)
                    await bridge.reconcile(coord, "5" * 32)
                    await bridge.clear_local(e, node.gate.path, "5" * 32)
                    assert e.providers.read("strata-operation")["state"] == "REFUSED"
                    assert not lease.held(e) and not lease.held(second)
                    assert gate.status("5" * 32)["idle"]
    second.db.close()
