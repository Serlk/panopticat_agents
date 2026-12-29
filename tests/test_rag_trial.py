"""Authenticated Atlas trials on disposable repositories and synthetic vectors."""

import json
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

from worker import lab_backup, local_order, memory, rag_trial
from worker import lab_registry as reg
from worker import rag_compare as rc
from worker.engine import Engine

from .test_rag_abstention import encode
from .test_rag_compare import vector
from .test_rag_reference import proposal
from .test_rag_reports import COMPARE, HISTORY, client, inputs, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@asynccontextmanager
async def patch_clients():
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encode) as embed,
    ):
        yield embed


async def make(e, c):
    data = await inputs(e)
    c.headers["x-csrf"] = await pair(e, c, "control")
    return data | {
        "calibration": [],
        "archive": True,
        "trial": {"action": "register", "independent": True},
    }


def action(body, ready, verb="run"):
    return body | {
        "trial": body["trial"] | {"action": verb, "receipt": ready["receipt"]}
    }


def statuses(e):
    return [
        s
        for (s,) in e.db.execute(
            "SELECT status FROM lab_history WHERE kind=? ORDER BY seq",
            (rag_trial.KIND,),
        )
    ]


async def send(c, body):
    response = await c.post(COMPARE, json=body)
    assert response.status_code == 200, response.text[:100]
    return response.json()


@host
@run
async def test_guarded(e):
    await verify_replay(e, "guarded")


@host
@run
async def test_budget(e):
    await verify_replay(e, "budget")


async def verify_replay(e, arm):
    async with client(e) as c:
        data = await make(e, c)
        if arm == "budget":
            data["context_budget"] = 128

        async def inspect(batch):
            assert statuses(e) == ["READY", "STARTED"]
            return await encode(batch)

        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=inspect) as embed,
        ):
            ready = (await send(c, data))["trial"]
            assert ready["candidate"] == arm and ready["status"] == "READY"
            assert (await send(c, data))["trial"] == ready
            assert statuses(e) == ["READY"] and not embed.called
            assert (await c.get(HISTORY)).json()["versions"] == []
            replay = action(data, ready)
            outcome = await send(c, replay)
            assert statuses(e) == ["READY", "STARTED", "RECORDED"]
            assert outcome["trial"]["receipt"] == ready["receipt"]
            assert outcome["trial"]["verdict"] == "NOT_MET"
            assert outcome["archive"]["version"] == 1
            assert (await c.get(HISTORY)).json()["report"]["trial"] == outcome["trial"]
            again = (await send(c, replay))["trial"]
            assert again["status"] == "RECORDED" and again["archive_version"] == 1
            assert embed.await_count == 1 and len(embed.await_args.args[0]) == 3
            assert (await c.get(HISTORY)).json()["versions"] == [1]
            ns = reg.scope(e, "demo")
            for digest, body in e.db.execute(
                "SELECT digest,body FROM lab_objects WHERE scope=?", (ns,)
            ):
                text = body + reg.read(e.root, ns, digest).decode()
                assert all(
                    x not in text
                    for x in [
                        "timing.py",
                        "zebraunique",
                        "unrelatedunknown",
                        rc.labels(rc.Comparison.model_validate(data)),
                    ]
                )


@host
@run
async def test_invalid_claims_and_input_drift(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        for override in [
            {"archive": False},
            {"calibration": ["calibrator" + str(i) for i in range(9)]},
            {"trial": {"action": "register", "independent": False}},
            {"context_budget": 2400},
            {"cases": data["cases"][:2]},
            {"trial": data["trial"] | {"verdict": "MET"}},
            {"trial": data["trial"] | {"receipt": "f" * 64}},
        ]:
            assert (await c.post(COMPARE, json=data | override)).status_code == 409
        assert not statuses(e)
        ready = (await send(c, data))["trial"]
        replay = action(data, ready)
        changed = [data["cases"][0] | {"relevance": {"app.py": 1}}, *data["cases"][1:]]
        for override in [
            {"cases": changed},
            {"k": 4},
            {"cases": data["cases"][::-1]},
            {"trial": replay["trial"] | {"receipt": "a" * 64}},
        ]:
            assert (await c.post(COMPARE, json=replay | override)).status_code == 409
        assert (
            await c.post(COMPARE, json=data | {"cases": changed})
        ).status_code == 409
        with patch.object(rag_trial, "methodology", return_value="f" * 64):
            assert (await c.post(COMPARE, json=replay)).status_code == 409
        with patch.object(local_order, "present", return_value=False):
            assert (await c.post(COMPARE, json=replay)).status_code == 409
        e.db.execute(
            "UPDATE rag_units SET vector=? WHERE path='timing.py'", (vector(False),)
        )
        assert (await c.post(COMPARE, json=replay)).status_code == 409
        assert not embed.called and statuses(e) == ["READY"]


@host
@run
async def test_csrf_permissions_and_cancel(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        await pair(e, c, "read")
        assert (await c.post(COMPARE, json=data)).status_code == 403
        c.headers["x-csrf"] = await pair(e, c, "control")
        assert (
            await c.post(COMPARE, json=data, headers={"x-csrf": "wrong"})
        ).status_code == 403
        ready = (await send(c, data))["trial"]
        assert (await send(c, action(data, ready, "cancel")))["trial"][
            "status"
        ] == "CANCELLED"
        assert (await send(c, action(data, ready)))["trial"]["status"] == "CANCELLED"
        assert statuses(e) == ["READY", "CANCELLED"] and not embed.called


@host
@run
async def test_interrupted_after_claim_is_not_replayed(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        ready = (await send(c, data))["trial"]
        run_once = action(data, ready)
        with patch.object(rag_trial, "finish", side_effect=ValueError("aborted")):
            assert (await c.post(COMPARE, json=run_once)).status_code == 409
        assert (await c.get(HISTORY)).json()["versions"] == []
        assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
        assert (await send(c, run_once))["trial"]["status"] == "INTERRUPTED"
        assert embed.await_count == 1


@host
@run
async def test_crash_and_restore(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        ready = (await send(c, data))["trial"]
        ns = reg.scope(e, "demo")
        key = e.db.execute(
            "SELECT id FROM lab_objects WHERE kind=?", (rag_trial.KIND,)
        ).fetchone()[0]
        with e.transaction():
            plan, obj = rag_trial.load(e, ns, key)
            rag_trial.transition(e, "demo", plan, obj, "STARTED")
        restarted = Engine(e.cfg, e.cwd)
        restarted.daemon = True
        async with client(restarted) as c2:
            c2.headers["x-csrf"] = await pair(restarted, c2, "control")
            assert (await send(c2, action(data, ready)))["trial"][
                "status"
            ] == "INTERRUPTED"
        assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
        other = data | {
            "context_budget": 128,
            "cases": [
                case | {"query": "different " + case["query"]} for case in data["cases"]
            ],
        }
        ready = (await send(c, other))["trial"]
        lab_backup.restrict_restored(e, e)
        assert (await c.post(COMPARE, json=action(other, ready))).status_code == 409
        assert not embed.called


@host
@run
async def test_sealed_advisor_link_is_revalidated(e):
    async with client(e) as c:
        data = await make(e, c)
        entry = await proposal(e)
        data["trial"]["proposal"] = {
            "task": entry["task_id"],
            "digest": entry["rag_proposal"],
        }
        ready = (await send(c, data))["trial"]
        assert ready["linked"]
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?",
            (json.dumps(entry | {"cleaned": True}), entry["task_id"]),
        )
        async with patch_clients() as embed:
            assert (await c.post(COMPARE, json=action(data, ready))).status_code == 409
            assert not embed.called


def test_gate_counts_only_positive_savings():
    b = {
        "outcome": "REVIEW_SAMPLE",
        "controls": 1,
        "baseline_bytes": 1200,
        "candidate_bytes": 901,
        "control_before": 200,
        "control_after": 0,
    }
    report = {
        "controls": 1,
        "positives": 2,
        "budget": b,
        "arms": {"current": {}, "budget": {"delta": {"mrr": {"loss": 0}}}},
    }
    assert rag_trial.decision(report, "budget")["verdict"] == "NOT_MET"
    b["candidate_bytes"] = 900
    assert rag_trial.decision(report, "budget")["verdict"] == "REVIEW_REQUIRED"
    report["arms"]["budget"]["delta"]["mrr"]["loss"] = 1
    assert rag_trial.decision(report, "budget")["verdict"] == "NOT_MET"


@host
@run
async def test_concurrent_claim_and_drift_inside_capture(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        ready = (await send(c, data))["trial"]
        req = action(data, ready)

        async def change(batch):
            assert (await c.post(COMPARE, json=req)).status_code == 409
            e.db.execute(
                "UPDATE rag_units SET vector=? WHERE path='timing.py'", (vector(False),)
            )
            return await encode(batch)

        embed.side_effect = change
        assert (await c.post(COMPARE, json=req)).status_code == 409
        assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
        assert embed.await_count == 1 and not (await c.get(HISTORY)).json()["versions"]


@host
@run
async def test_no_peeking_or_reuse_of_overlapping_holdout(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        ready = (await send(c, data))["trial"]
        exploratory = data.copy()
        del exploratory["trial"]
        assert (await c.post(COMPARE, json=exploratory)).status_code == 409
        assert (
            await c.post(COMPARE, json=data | {"context_budget": 128})
        ).status_code == 409
        altered = data | {
            "cases": [
                data["cases"][0] | {"query": "  ZEBRAUNIQUE  "},
                data["cases"][1],
                data["cases"][2] | {"query": "othercontrol"},
            ]
        }
        assert (await c.post(COMPARE, json=altered)).status_code == 409
        assert not embed.called
        await send(c, action(data, ready))
        assert (await c.post(COMPARE, json=altered)).status_code == 409
        assert embed.await_count == 1
        lab_backup.restrict_restored(e, e)
        archive = (await c.get(HISTORY)).json()["report"]
        assert archive["trial"]["historical"] is True


@host
@run
async def test_backup_before_registration_does_not_restore_holdout(e):
    import tempfile
    from pathlib import Path

    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        with tempfile.TemporaryDirectory() as tmp:
            earlier = Engine(
                e.cfg.model_copy(update={"workspace_root": str(Path(tmp) / "prior")}),
                e.cwd,
            )
            e.db.backup(earlier.db)
            ready = (await send(c, data))["trial"]
            await send(c, action(data, ready))
            lab_backup.restrict_restored(e, earlier)
            earlier.daemon = True
            async with client(earlier) as back:
                back.headers["x-csrf"] = await pair(earlier, back, "control")
                assert (await back.post(COMPARE, json=data)).status_code == 409
                assert not statuses(earlier)
            assert embed.await_count == 1


def test_methodology_covers_runtime_and_ranking_dependencies(tmp_path):
    modules = sorted((reg.ROOT / "worker").glob("*.py"))
    manifest = {
        p.relative_to(reg.ROOT).as_posix(): reg.sha(p.read_bytes()) for p in modules
    }
    assert {
        "worker/" + name
        for name in (
            "structure.py",
            "retrieval.py",
            "semantic_backends.py",
            "lab_rank_driver.py",
            "rag_trial.py",
        )
    } <= manifest.keys()
    assert reg.service_digest() == reg.sha(reg.encode(manifest))
    folder = tmp_path / "worker"
    folder.mkdir()
    with patch.object(reg, "ROOT", tmp_path):
        init = folder / "__init__.py"
        init.touch()
        src = folder / "structure.py"
        src.write_bytes(b"abc")
        digest = rag_trial.methodology()
        src.write_bytes(b"abd")
        assert rag_trial.methodology() != digest
        src.write_bytes(b"abc")
        assert rag_trial.methodology() == digest
        extra = tmp_path / "tool"
        extra.write_bytes(b"new")
        assert reg.service_digest(["tool"]) != reg.service_digest()
        src.unlink()
        src.symlink_to(extra)
        with pytest.raises((ValueError, OSError)):
            rag_trial.methodology()
        src.unlink()
        src.hardlink_to(extra)
        with pytest.raises(ValueError):
            rag_trial.methodology()


@host
@run
async def test_cancellation_after_refresh_and_crash_with_method_drift(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        ready = (await send(c, data))["trial"]
        e.db.execute(
            "UPDATE rag_units SET vector=? WHERE path='timing.py'", (vector(False),)
        )
        assert (await send(c, action(data, ready, "cancel")))["trial"][
            "status"
        ] == "CANCELLED"
        assert not embed.called
        other = data | {
            "cases": [
                case | {"query": "alternate " + case["query"]} for case in data["cases"]
            ]
        }
        ready = (await send(c, other))["trial"]
        ns = reg.scope(e, "demo")
        key = e.db.execute(
            "SELECT id FROM lab_objects WHERE kind=? AND digest=?",
            (rag_trial.KIND, ready["receipt"]),
        ).fetchone()[0]
        with e.transaction():
            plan, obj = rag_trial.load(e, ns, key)
            rag_trial.transition(e, "demo", plan, obj, "STARTED")
        with patch.object(rag_trial, "methodology", return_value="a" * 64):
            assert (await c.post(COMPARE, json=action(other, ready))).status_code == 409
        assert statuses(e)[-1] == "INTERRUPTED" and not embed.called


@host
@run
async def test_exploratory_peek_disqualifies_this_session_without_storage(e):
    async with client(e) as c, patch_clients() as embed:
        data = await make(e, c)
        exploratory = data.copy()
        del exploratory["trial"]
        exploratory["archive"] = False
        await send(c, exploratory)
        assert not e.db.execute("SELECT 1 FROM lab_holdouts").fetchone()
        assert (await c.post(COMPARE, json=data)).status_code == 409
        assert not statuses(e) and embed.await_count == 1
        assert not any("zebraunique" in item for item in e.atlas_explored)


def test_guarded_never_trades_useful_answers_for_negative_controls():
    g = {"prevented_false_hits": 1, "lost_relevant": 0, "baseline_answered": 2}
    report = {
        "controls": 1,
        "positives": 2,
        "guard": g,
        "arms": {
            "current": {"false_hits": 1},
            "guarded": {"false_hits": 0, "delta": {"recall_at_k": {"loss": 0}}},
        },
    }
    assert rag_trial.decision(report, "guarded")["verdict"] == "REVIEW_REQUIRED"
    g["lost_relevant"] = 1
    assert rag_trial.decision(report, "guarded")["verdict"] == "NOT_MET"
    g.update(lost_relevant=0, baseline_answered=0)
    assert rag_trial.decision(report, "guarded")["verdict"] == "NOT_MET"


@host
@run
async def test_archive_rechecks_plan_and_audit(e):
    async with client(e) as c, patch_clients():
        data = await make(e, c)
        ready = (await send(c, data))["trial"]
        await send(c, action(data, ready))
        assert (await c.get(HISTORY)).status_code == 200
        e.db.execute(
            "DELETE FROM lab_history WHERE kind=? AND status='STARTED'",
            (rag_trial.KIND,),
        )
        assert (await c.get(HISTORY)).status_code == 409
        assert (await c.post(COMPARE, json=data)).status_code == 409
