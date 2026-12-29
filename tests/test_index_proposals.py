"""Index optimization lifecycle on disposable projects and deterministic vectors."""

import json
import sqlite3
from unittest.mock import patch

import pytest

from worker import atlas, lab_backup, local_order, memory, shadow_policy
from worker import index_proposals as proposals
from worker import index_versions as iv
from worker.engine import Engine

from .test_file_view import commit
from .test_index_versions import CASES, PID, control, encode, init, live
from .test_memory import vector
from .test_rag_reports import client, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def view(e):
    pin, _, git, _ = memory.scope(e, PID, False)
    return proposals.snapshot(e, PID, pin, memory.head(git))


async def pending(e):
    await init(e)
    before = live(e)
    seen = view(e)
    report = shadow_policy.report(e, PID, [])
    assert report["optimization"]["missing"] == seen["missing"] > 0
    assert "token" not in report["optimization"]
    assert report["findings"][0]["code"] == "VECTOR_GAPS"
    await control(e, "propose", proposal=seen["token"])
    ident = view(e)["draft"]
    assert ident and view(e)["items"][0]["stage"] == "PROPOSED"
    await control(e, "plan", proposal=ident, cases=CASES)
    assert view(e)["items"][0]["stage"] == "EXPERIMENT_PENDING" and live(e) == before
    return ident


async def ready(e):
    ident = await pending(e)
    await control(e, "extend", proposal=ident)
    assert iv.trial(e.db, PID)["id"] == ident
    while iv.trial(e.db, PID)["state"] == "BUILDING":
        assert await atlas.fill(e, PID)
    assert view(e)["items"][0]["stage"] == "EXPERIMENT_RUNNING"
    return ident


@host
@run
async def test_fixed_inputs_switch_and_rollback(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode) as calls,
    ):
        ident = await ready(e)
        original = live(e)
        previous = calls.call_count
        with pytest.raises(ValueError):
            await control(
                e, "evaluate", cases=[CASES[0] | {"query": "swapped"}, CASES[1]]
            )
        assert calls.call_count == previous
        await control(e, "evaluate", cases=list(reversed(CASES)))
        row = view(e)["items"][0]
        assert (
            row["stage"] == "VALIDATED" and row["evaluation"]["case_regressions"] == 0
        )
        assert row["evaluation"]["candidate"]["mrr"] == 1
        with pytest.raises(ValueError):
            await control(e, "evaluate")
        with pytest.raises(ValueError):
            await control(e, "activate", receipt="a" * 64)
        assert live(e) == original
        e.db.execute("""CREATE TRIGGER refused BEFORE INSERT ON events WHEN NEW.event_type='LAB_OPTIMIZATION_APPLIED'
                    BEGIN SELECT RAISE(ABORT,'artificial failure'); END;""")
        with pytest.raises(sqlite3.IntegrityError):
            await control(e, "activate")
        assert live(e) == original and view(e)["items"] == [row]
        e.db.execute("DROP TRIGGER refused")
        await control(e, "activate")
        assert iv.alias(e.db, PID)[1] == ident
        again = Engine(e.cfg, e.cwd)
        again.daemon = True
        try:
            current = view(again)["items"][0]
            assert not current["historical"]
            assert [x["stage"] for x in current["history"]] == [
                "OBSERVED",
                "PROPOSED",
                "EXPERIMENT_PENDING",
                "EXPERIMENT_RUNNING",
                "VALIDATED",
                "APPROVED",
                "APPLIED",
            ]
            await control(again, "rollback")
            assert live(again) == original
            await control(again, "retire")
            assert view(again)["items"][0]["stage"] == "ROLLED_BACK"
        finally:
            again.db.close()
        saved = proposals.get(e.db, PID, ident)
        assert "case_digest" not in current
        for secret in ("arithmetic implementation", "app.py", "test_app.py"):
            assert secret not in json.dumps([saved, e.events()])


@host
@run
async def test_aggregate_gain_cannot_hide_regression(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await ready(e)

        # Both queries prefer test_app.py. Adding it pushes app.py down to rank two.
        async def prefer_test(rows):
            return [vector(False) for _ in rows]

        with patch.object(memory, "embed", side_effect=prefer_test):
            await control(e, "evaluate")
        result = json.loads(iv.trial(e.db, PID)["assessment"])
        assert result["baseline"]["mrr"] == 0.5
        assert result["candidate"]["mrr"] == 0.75
        assert result["case_regressions"] == 1 and not result["improved"]
        assert view(e)["items"][0]["stage"] == "REJECTED"
        with pytest.raises(ValueError):
            await control(e, "activate")
        with pytest.raises(ValueError):
            await control(e, "evaluate")
        await control(e, "retire")


@host
@run
async def test_cross_scope_replay_and_rejection(e):
    ident = await pending(e)
    with pytest.raises(ValueError):
        await control(e, "plan", proposal=ident, cases=CASES)
    assert proposals.get(e.db, "other", ident) is None
    e.cfg.allowed_projects[PID].exclude = ["app.py"]
    assert view(e) is None
    assert proposals.observation(e, PID) is None
    e.cfg.allowed_projects[PID].exclude = []
    await control(e, "reject", proposal=ident)
    with (
        patch.object(local_order, "present", return_value=True),
        pytest.raises(ValueError),
    ):
        await control(e, "extend", proposal=ident)
    assert not iv.trial(e.db, PID)
    assert view(e)["items"][0]["stage"] == "REJECTED"
    for _ in range(21):
        await control(e, "propose", proposal=view(e)["token"])
        await control(e, "reject", proposal=view(e)["draft"])
    assert len(view(e)["items"]) == 20 and not proposals.get(e.db, PID, ident)


@host
@run
async def test_changed_revision_and_restore(e):
    ident = await pending(e)
    restored = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "other")}), e.cwd
    )
    try:
        e.db.backup(restored.db)
        lab_backup.restrict_restored(e, restored)
        assert (
            view(restored)["items"][0]["historical"] and view(restored)["draft"] is None
        )
        with (
            patch.object(local_order, "present", return_value=True),
            pytest.raises(ValueError),
        ):
            await control(restored, "extend", proposal=ident)
    finally:
        restored.db.close()
    (e.cwd / "app.py").write_text("print(1)\n")
    commit(e.cwd)
    await atlas.refresh(e, PID)
    assert view(e)["items"][0]["historical"] and not view(e)["draft"]
    with pytest.raises(ValueError):
        await control(e, "plan", proposal=ident, cases=CASES)


@host
@run
async def test_authenticated_operator_only(e):
    await init(e)
    op = {
        "action": "propose",
        "revision": view(e)["revision"],
        "confirmed": True,
        "epoch": 0,
        "proposal": view(e)["token"],
    }
    endpoint = "/api/index/demo"
    async with client(e) as c:
        assert (await c.post(endpoint, json=op)).status_code == 401
        await pair(e, c, "read")
        assert (await c.post(endpoint, json=op)).status_code == 403
        token = await pair(e, c, "control")
        assert (await c.post(endpoint, json=op)).status_code == 403
        c.headers["x-csrf"] = token
        assert (
            await c.post(endpoint, json=op | {"stage": "APPLIED"})
        ).status_code == 422
        assert (
            await c.post(endpoint, json=op | {"proposal": "1" * 64})
        ).status_code == 409
        assert (await c.post(endpoint, json=op)).is_success
        assert (await c.post(endpoint, json=op)).status_code == 409
        result = (await c.get("/api/lab/demo")).json()["shadow"]["optimization"]
        assert result["items"][0]["stage"] == "PROPOSED" and "token" not in result


@host
@run
async def test_restore_discards_linked_jobs_and_preserves_rollback(e):
    def copy(state):
        restored = Engine(
            e.cfg.model_copy(update={"workspace_root": str(e.root.parent / state)}),
            e.cwd,
        )
        e.db.backup(restored.db)
        lab_backup.restrict_restored(e, restored)
        assert view(restored)["items"][0]["historical"]
        return restored

    async def verify_removed(state):
        t = iv.trial(e.db, PID)
        assert t["state"] == state
        restored = copy(state)
        try:
            assert not iv.trial(restored.db, PID)
            assert not restored.db.execute(
                "SELECT 1 FROM atlas_variant WHERE project=?", (PID,)
            ).fetchone()
            assert live(restored) == live(e)
            assert iv.alias(restored.db, PID) == (
                iv.alias(e.db, PID)[0] + 1,
                t["parent"],
            )
            with pytest.raises(ValueError):
                await control(restored, "activate", id=t["id"], receipt=t["receipt"])
        finally:
            restored.db.close()

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        ident = await pending(e)
        original = live(e)
        await control(e, "extend", proposal=ident)
        await verify_removed("BUILDING")
        while iv.trial(e.db, PID)["state"] == "BUILDING":
            assert await atlas.fill(e, PID)
        await verify_removed("READY")
        await control(e, "evaluate")
        await verify_removed("EVALUATED")
        await control(e, "activate")
        restored = copy("ACTIVE")
        try:
            assert iv.trial(restored.db, PID)["state"] == "ACTIVE"
            await control(restored, "rollback")
            assert live(restored) == original
        finally:
            restored.db.close()


@host
@run
async def test_owner_disables_rag_or_fills_gaps(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        ident = await pending(e)
        e.cfg.agent_rag = False
        assert proposals.observation(e, PID) is None
        assert shadow_policy.report(e, PID, [])["optimization"] is None
        with pytest.raises(ValueError):
            await control(e, "extend", proposal=ident)
        e.cfg.agent_rag = True
        while view(e)["missing"]:
            assert await atlas.fill(e, PID)
        with pytest.raises(ValueError):
            await control(e, "extend", proposal=ident)
        await control(e, "reject", proposal=ident)
        assert view(e)["items"][0]["stage"] == "REJECTED"


@host
@run
async def test_failed_build_and_abandoned_trial(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=ValueError("test-only")),
    ):
        ident = await pending(e)
        await control(e, "extend", proposal=ident)
        with pytest.raises(ValueError):
            await atlas.fill(e, PID)
        assert view(e)["items"][0]["stage"] == "REJECTED"
        await control(e, "retire")
        await control(e, "propose", proposal=view(e)["token"])
        ident = view(e)["draft"]
        await control(e, "plan", proposal=ident, cases=CASES)
        await control(e, "extend", proposal=ident)
        await control(e, "retire")
        assert view(e)["items"][0]["stage"] == "REJECTED"


@host
@run
async def test_last_authorization_changed_pin(e):
    await init(e)
    seen = view(e)
    op = iv.Control(
        action="propose",
        proposal=seen["token"],
        epoch=0,
        revision=seen["revision"],
        confirmed=True,
    )

    def revoke():
        e.cfg.allowed_projects[PID].exclude = ["app.py"]

    with pytest.raises(ValueError, match="changed index scope"):
        await iv.perform(e, PID, op, revoke)
    assert e.db.execute("SELECT COUNT(*) FROM atlas_proposals").fetchone()[0] == 0


@host
@run
async def test_fixed_baseline_detects_mask_and_byte_changes(e):
    ident = await pending(e)
    before = live(e)
    for sql, args in (
        ("UPDATE rag_units SET vector=? WHERE path='app.py'", (vector(False),)),
        (
            "UPDATE rag_units SET vector=CASE WHEN path='test_app.py' THEN ? END",
            (vector(),),
        ),
    ):
        e.db.execute(sql, args)
        assert view(e)["missing"] and view(e)["draft"] == ident
        with (
            patch.object(local_order, "present", return_value=True),
            pytest.raises(ValueError, match="changed plan"),
        ):
            await control(e, "extend", proposal=ident)
        assert iv.trial(e.db, PID) is None
        assert not e.db.execute("SELECT 1 FROM atlas_variant").fetchone()
        e.db.executemany(
            "UPDATE rag_units SET vector=? WHERE rowid=?", [(v, i) for i, v in before]
        )
    await control(e, "reject", proposal=ident)


@host
@run
async def test_packed_regression_vetoes_clean_vector_gain(e):
    import struct

    await init(e)
    await control(e, "propose", proposal=view(e)["token"])
    ident = view(e)["draft"]
    cases = [
        CASES[0] | {"query": "arithmetic test"},
        CASES[1] | {"query": "verification"},
    ]
    await control(e, "plan", proposal=ident, cases=cases)
    start = live(e)

    async def close_second(rows):
        if rows[0]["task"] == "document":
            return [struct.pack("<256f", 0.8, 0.6, *([0] * 254)) for _ in rows]
        return [vector(), vector(False)]

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=close_second),
    ):
        await control(e, "extend", proposal=ident)
        assert await atlas.fill(e, PID)
        await control(e, "evaluate", cases=cases)
    result = json.loads(iv.trial(e.db, PID)["assessment"])
    assert result["candidate"]["mrr"] == 1 and result["case_regressions"] == 0
    assert result["packed"]["case_regressions"] == 1, result
    assert result["packed"]["case_gains"] == 1
    assert view(e)["items"][0]["stage"] == "REJECTED"
    with pytest.raises(ValueError):
        await control(e, "activate")
    assert live(e) == start


@host
@run
async def test_old_approval_cannot_activate_but_active_can_roll_back(e):
    def protocol(value):
        e.db.execute(
            "UPDATE atlas_proposals SET body=json_set(body,'$.protocol',?) WHERE project=?",
            (value, PID),
        )

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        ident = await pending(e)
        original = live(e)
        protocol("atlas-gaps-v1")
        assert view(e)["items"][0]["requires_restart"]
        with pytest.raises(ValueError):
            await control(e, "extend", proposal=ident)
        protocol(proposals.PROTOCOL)
        await control(e, "extend", proposal=ident)
        assert await atlas.fill(e, PID)
        protocol("atlas-gaps-v1")
        with pytest.raises(ValueError):
            await control(e, "evaluate")
        protocol(proposals.PROTOCOL)
        await control(e, "evaluate")
        protocol("atlas-gaps-v1")
        assert view(e)["items"][0]["requires_restart"]
        with pytest.raises(ValueError, match="new trial required"):
            await control(e, "activate")
        assert live(e) == original
        protocol(proposals.PROTOCOL)
        await control(e, "activate")
        protocol("atlas-gaps-v1")
        assert not view(e)["items"][0]["requires_restart"]
        await control(e, "rollback")
        assert live(e) == original


@host
@run
async def test_replay_matches_materialized_versions_and_binds_tie_order(e):
    from worker import briefing, rag_compare

    async def actual():
        queries = await encode([{"text": c["query"]} for c in CASES])
        return sum(
            len(
                briefing.encode(
                    rag_compare.rank(
                        e.db, PID, c["query"], memory.unpack(q), "current", 5
                    )[0]
                ).encode()
            )
            for c, q in zip(CASES, queries, strict=True)
        )

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode),
    ):
        await ready(e)
        before = await actual()
        await control(e, "evaluate")
        result = view(e)["items"][0]["evaluation"]["packed"]
        pin, _, git, _ = memory.scope(e, PID, False)
        public = iv.status(e, PID, pin, memory.head(git))["trial"]["evaluation"]
        assert "case_digest" not in public and "layout" not in public["packed"]
        assert result == public["packed"]
        assert result["baseline_bytes"] == before
        e.db.execute("UPDATE rag_units SET rowid=rowid+100")
        with pytest.raises(ValueError, match="new trial required"):
            await control(e, "activate")
        e.db.execute("UPDATE rag_units SET rowid=rowid-100")
        await control(e, "activate")
        assert result["candidate_bytes"] == await actual()
        await control(e, "rollback")
        assert before == await actual()


@host
@run
async def test_interleaved_background_fill_does_not_confirm_stale_plan(e):
    await init(e)
    await control(e, "propose", proposal=view(e)["token"])
    ident = view(e)["draft"]
    before = iv.planned_baseline
    original = memory.bounded_read

    def fill():
        e.db.execute(
            "UPDATE rag_units SET vector=? WHERE rowid=(SELECT min(rowid) FROM rag_units WHERE vector IS NULL)",
            (vector(False),),
        )

    async def raced(func, *args):
        result = await original(func, *args)
        if func is before:
            fill()
        return result

    with (
        patch.object(memory, "bounded_read", side_effect=raced),
        pytest.raises(ValueError, match="baseline advanced"),
    ):
        await control(e, "plan", proposal=ident, cases=CASES)
    assert view(e)["items"][0]["stage"] == "PROPOSED"
    await control(e, "plan", proposal=ident, cases=CASES)
    assert not view(e)["items"][0]["requires_restart"]
    fill()
    assert view(e)["missing"] and view(e)["items"][0]["requires_restart"]
    await control(e, "reject", proposal=ident)
