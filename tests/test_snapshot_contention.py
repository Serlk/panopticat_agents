"""No model calls. Synthetic Git, real WAL contention and controlled process failures."""

import asyncio
import errno
import subprocess
import sys
from unittest.mock import patch

import pytest

from worker import dispatch, runtime, trees

from .snapshot_contention import probe
from .test_lease_contention import writer
from .test_proposals import setup
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run, submit


@pytest.mark.parametrize("case", ["base", "edit", "reply", "unit"])
def test_wal_contention_never_reexecutes_command_or_request(e, case):
    row = asyncio.run(probe(e, case))
    assert 0 < row.pop("tick_ms") < 250
    edit = case in {"edit", "reply"}
    assert row == {
        "calls": 1,
        "commands": int(edit),
        "changed": edit,
        "error": None,
        "review_events": int(edit),
        "status": "REVIEW_PENDING" if edit else "COMPLETED",
    }
    t = e.all()[0]
    assert not t.get("approval") and not t.get("tested")
    assert t["attempts"][-1]["delivery"] == "RETURNED"
    assert (
        not e.db.in_transaction and not e.db.execute("SELECT 1 FROM units").fetchone()
    )
    assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 350
    assert e.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    if edit:
        assert t["authors"] == ["kimi"] and t["changed"] == ["app.py"]
        with pytest.raises(ValueError):
            e.apply(t["task_id"], t["result_revision"])


@pytest.mark.parametrize("case", ["cancel", "revoke"])
def test_forbid_publish_after_offline_returns(e, case):
    row = asyncio.run(probe(e, case))
    assert row["status"] == ("CANCELLED" if case == "cancel" else "FAILED")
    assert not row["changed"] and not row["review_events"]
    assert row["calls"] == row["commands"] == 1
    t = e.all()[0]
    assert not t["authors"] and not t.get("artifact_count")
    a, b = e.data(t)
    assert a == b


@run
async def test_fatal_interruption_in_final_commit_has_no_automatic_replay(e):
    row = await probe(e, "restart")
    assert row["calls"] == 1 and row["error"] == "PowerLoss"
    assert row["changed"] and not row["review_events"] and not row["requeued"]
    t = e.all()[0]
    assert t["status"] == "WAITING_FOR_PROVIDER" and t["reason"] == "uncertain"
    assert e.providers.choose(t) == (None, "uncertain")
    assert not e.providers.options("kimi").get("last_success")
    assert not t.get("tested") and not t.get("approval")
    with pytest.raises(ValueError):
        await e.takeover(t["task_id"])


@pytest.mark.parametrize("pid", ["kimi", "codex"])
def test_ambiguous_transport_fences_all_providers(e, pid):
    a = Fake(pid, "uncertain")
    other = Fake("codex" if pid == "kimi" else "kimi")
    configure(e, a, other)
    t = asyncio.run(submit(e, provider=pid, kind="research"))
    assert t["status"] == "WAITING_FOR_PROVIDER" and t["reason"] == "uncertain"
    assert len(a.calls) == 1 and not other.calls
    with patch.object(e, "start") as start:
        e.providers.tick()
        start.assert_not_called()


@pytest.mark.parametrize("mode", ["command", "proposal", "disk"])
def test_failed_candidate_publication_keeps_last_committed_revision(e, mode):
    if mode == "proposal":
        setup(e, [{"op": "create", "path": "extra.py", "after": "a=1"}])
    else:

        async def edit(*args):
            await args[-1]("edit")
            return "s", {"summary": "result"}, 1

        configure(e, Fake("kimi", edit))
    e.db.execute("""CREATE TEMP TRIGGER deny_candidate BEFORE INSERT ON jobs
       WHEN json_extract(NEW.body,'$.result_revision')<>json_extract(NEW.body,'$.base_hash')
       BEGIN SELECT RAISE(ABORT,'rollback candidate'); END""")

    async def offline(cfg, files, **kw):
        return (
            files | {"extra.py": trees.encode(b"a=1")},
            {},
            {"code": 0, "output": "ok"},
        )

    durable = dispatch.durable

    def write(path, data):
        if mode == "disk" and b"extra.py" in data:
            raise OSError(errno.ENOSPC, "no space")
        durable(path, data)

    with (
        patch.object(dispatch, "durable", write),
        patch.object(runtime, "offline", offline),
    ):
        t = asyncio.run(submit(e))
    if mode == "disk":
        assert t["status"] == "WAITING_FOR_PROVIDER" and t["reason"] == "uncertain"
        assert t["attempts"][-1]["delivery"] == "UNKNOWN"
    else:
        assert t["status"] == "FAILED"
    assert t["base_hash"] == t["result_revision"]
    assert not t["authors"] and not t.get("changed") and not t.get("approval")
    a, b = e.data(t)
    assert a == b and "extra.py" not in b
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE event_type IN ('FILE_CHANGED','REVIEW_REQUESTED')"
    ).fetchone()
    assert not e.db.in_transaction
    assert sum(len(a.calls) for a in e.providers.adapters.values()) == 1


@pytest.mark.parametrize("action", ["revoke", "cancel", "transfer"])
def test_registration_rechecks_grant_after_wait_without_spawn(e, action):
    async def invoke(*args):
        i = e.all()[0]["task_id"]
        with writer(e) as peer:
            peer.execute("BEGIN IMMEDIATE")
            if action == "transfer":
                peer.execute(
                    """UPDATE jobs SET body=json_set(body,'$.owner','peer') WHERE id=?""",
                    (i,),
                )
            if action == "cancel":
                peer.execute("INSERT INTO signals VALUES(?,'cancel')", (i,))
            loop = asyncio.get_running_loop()
            if action == "revoke":
                loop.call_later(
                    0.01, lambda: e.cfg.allowed_projects["demo"].providers.clear()
                )
            loop.call_later(0.04, peer.commit)
            await runtime.run(e.cfg, ["/usr/bin/false"], b"", 100, 2)
        raise AssertionError("unreachable")

    configure(e, Fake("kimi", invoke))
    with patch.object(asyncio, "create_subprocess_exec") as spawn:
        t = asyncio.run(submit(e, kind="research"))
        spawn.assert_not_called()
    assert not e.db.execute("SELECT 1 FROM units").fetchone()
    if action == "transfer":
        assert t["owner"] == "peer" and t["status"] == "RUNNING"
    else:
        assert t["status"] == ("CANCELLED" if action == "cancel" else "FAILED")


@run
async def test_real_owner_exit_after_request_is_quarantined(e):
    # The child has its own engine, no inherited handles and a fake provider.
    code = """
import sys,os,asyncio
from pathlib import Path
from worker.policy import ROOT,load
from worker.engine import Engine
from tests.test_providers import Fake,configure
from tests.test_system import submit
cfg=load(ROOT/'config.example.toml')
cfg.workspace_root=sys.argv[1]
cfg.allowed_projects["demo"].path=sys.argv[2]
e=Engine(cfg,Path(sys.argv[2]))
async def die(*args):
    os._exit(37)
configure(e,Fake("kimi",die))
asyncio.run(submit(e,kind="research"))
"""
    proc = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-B", "-c", code, str(e.root), str(e.cwd)],
        timeout=12,
    )
    assert proc.returncode == 37
    before = e.all()[0]
    assert (
        before["status"] == "RUNNING"
        and before["attempts"][-1]["delivery"] == "MAY_HAVE_SENT"
    )
    a, b = Fake("kimi"), Fake("codex")
    configure(e, a, b)
    for _ in range(2):
        await e.recover()
        e.providers.tick()
    assert not e.live and not a.calls and not b.calls
    assert e.all()[0]["reason"] == "uncertain"


@run
async def test_failed_static_read_is_not_evidence_even_if_adapter_claims_success(e):
    import sqlite3

    from . import test_static_read as reads

    reads.setup(e)

    async def work(cfg, folder, prompt, sid, execute):
        for name in ("geometry", "verify"):
            await execute({"tool": "read_skill", "name": name})
        await execute({"tool": "read_file", "path": "app.py"})
        with (
            patch.object(e, "save", side_effect=sqlite3.IntegrityError("injected")),
            pytest.raises(sqlite3.IntegrityError),
        ):
            await execute({"tool": "read_file", "path": "test_app.py"})
        return None, {"summary": "inspected"}, 32

    configure(e, Fake("codex", work))
    t = await reads.delegate(e)
    assert t["status"] == "FAILED" and t["reason"] == "incomplete_static_read"
    assert set(t["attempts"][-1]["inspection"]["files_read"]) == {"app.py"}


@run
async def test_late_quota_signal_does_not_unfence_unknown_response(e):
    with writer(e) as peer:

        async def hold(*args):
            peer.execute("BEGIN IMMEDIATE")
            return None, {"summary": "done"}, 1

        a, b = Fake("kimi", hold), Fake("codex")
        configure(e, a, b)
        e.db.execute("PRAGMA busy_timeout=35")
        t = await submit(e, provider="kimi", kind="research")
        i = t["task_id"]
        assert i in e.unsent and e.unsent[i][1] == "uncertain"
        peer.rollback()
    e.signal(i, "quota")
    e._retire_unsent()
    assert e.get(i)["reason"] == "uncertain"
    assert e.providers.choose(e.get(i)) == (None, "uncertain")
    e.providers.tick()
    assert not e.live and len(a.calls) == 1 and not b.calls


@pytest.mark.parametrize(
    "reason", ["timeout", "interrupted", "peer_quota", "network", "cli"]
)
def test_unconfirmed_delivery_cannot_trigger_automatic_handoff(e, reason):
    async def fail(*args):
        if reason == "peer_quota":
            e.signal(e.all()[0]["task_id"], "quota")
            raise asyncio.CancelledError
        raise runtime.Failure(reason)

    a, b = Fake("kimi", fail), Fake("codex")
    configure(e, a, b)
    t = asyncio.run(submit(e, provider="kimi", kind="research"))
    assert t["status"] == "WAITING_FOR_PROVIDER" and len(a.calls) == 1 and not b.calls
    assert e.providers.choose(t) == (None, "uncertain")
    with pytest.raises(ValueError):
        asyncio.run(e.takeover(t["task_id"]))


@run
async def test_pre_protocol_running_record_has_no_proof_of_non_delivery(e):
    from .test_provider_contention import queued

    i, a = queued(e, "codex")
    t = e.task(i)
    t.update(status="RUNNING", owner="codex", attempts=[{"provider": "codex", "at": 1}])
    e.save(t)
    await e.recover()
    assert e.get(i)["reason"] == "uncertain" and not a.calls
    assert e.providers.choose(e.get(i)) == (None, "uncertain")


@run
async def test_proposal_revision_moves_during_commit_wait(e):
    from .test_file_view import commit

    setup(e, [{"op": "create", "path": "new.py", "after": "result"}])
    original = dispatch.stage
    pin = trees.pinned
    bumped = asyncio.Event()
    started = False

    def advance():
        (e.cwd / "new.md").write_text("new head")
        commit(e.cwd)
        peer.rollback()
        bumped.set()

    loop = asyncio.get_running_loop()

    def stage(*args, **kwargs):
        nonlocal started
        candidate = original(*args, **kwargs)
        if not kwargs.get("base"):
            peer.execute("BEGIN IMMEDIATE")
            started = True
        return candidate

    def check(*args):
        nonlocal started
        result = pin(*args)
        if started:
            started = False
            loop.call_soon_threadsafe(loop.call_later, 0.01, advance)
        return result

    with (
        writer(e) as peer,
        patch.object(dispatch, "stage", stage),
        patch.object(trees, "pinned", check),
    ):
        t = await submit(e, provider="codex")
    assert bumped.is_set() and t["status"] == "FAILED" and t["reason"] == "base_changed"
    assert t["base_hash"] == t["result_revision"] and not t["authors"]
    assert not (e.cwd / "new.py").exists()


@run
async def test_rejected_unit_on_provider_pause(e):
    async def work(*args):
        with writer(e) as peer:
            peer.execute("BEGIN IMMEDIATE")
            peer.execute(
                "UPDATE provider_state SET body=json_set(body,'$.paused',1) WHERE id='provider/kimi'"
            )
            asyncio.get_running_loop().call_later(0.04, peer.commit)
            await runtime.run(e.cfg, ["/usr/bin/false"], b"", 100, 2)

    configure(e, Fake("kimi", work))
    with patch.object(asyncio, "create_subprocess_exec") as spawn:
        t = await submit(e, kind="research")
        spawn.assert_not_called()
    assert t["status"] == "FAILED"
    assert not e.db.execute("SELECT 1 FROM units").fetchone()


@run
async def test_title_snapshot_changed_during_publication_wait_is_not_saved(e):
    from worker import board, local_order, usage

    from . import test_local_order as order

    async def work(*args):
        return None, order.OUTPUT, 1

    codex, _ = order.setup(e, work)
    row = board.lookup(e, local_order.snapshot(e, "demo")[0][0][0])
    original = usage.record
    with writer(e) as peer:

        def update():
            peer.rollback()
            board.save(e, row | {"title": "Updated synthetic title"})

        def hold(*args):
            original(*args)
            # Schedule a write at the terminal transaction boundary.
            asyncio.get_running_loop().call_soon(update)

        before = dispatch.publication

        def publish(*args, **kwargs):
            if kwargs.get("terminal") and kwargs.get("active", True):
                peer.execute("BEGIN IMMEDIATE")
            return before(*args, **kwargs)

        with (
            patch.object(local_order, "present", return_value=False),
            patch.object(usage, "record", hold),
            patch.object(dispatch, "publication", publish),
        ):
            await local_order.cycle(e)
            await asyncio.gather(*e.live.values())
    t = e.all()[0]
    assert len(codex.calls) == 1 and t["status"] == "FAILED"
    assert not t.get("order_result") and not t.get("rag_spec")
