"""One-shot reranker experiments using only disposable arithmetic fixtures."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worker import (
    lab_metrics,
    lab_rank_driver,
    lab_release,
    local_order,
    memory,
    rag_reports,
    rag_shadow,
)
from worker import lab_registry as reg
from worker import rag_compare as rc
from worker import rag_rerank_trial as rules

from .test_rag_compare import fake, init, vector
from .test_rag_reports import COMPARE, HISTORY, client, pair
from .test_rag_shadow import active, sample
from .test_rag_trial import action, send, statuses
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def request(op):
    op.cases.extend(
        [
            rc.Question(query="retry_delay", relevance={"timing.py": 1}),
            rc.Question(query="test_app", relevance={"test_app.py": 1}),
            rc.Question(query="timing", relevance={"timing.py": 1}),
            rc.Question(query="absentcontrol", no_answer=True, relevance={}),
        ]
    )
    return op.model_dump() | {
        "archive": True,
        "trial": {"action": "register", "independent": True},
    }


@asynccontextmanager
async def setup(e):
    op = sample(await init(e))
    directory, model = await active(e, op)
    data = request(op)
    with (
        patch.object(lab_release, "PUBLIC", directory),
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as embed,
    ):
        async with client(e) as c:
            c.headers["x-csrf"] = await pair(e, c, "control")
            yield c, data, model, embed


@host
@run
async def test_registered_comparison(e):
    async with setup(e) as (c, data, model, embed):
        with (
            patch.object(memory, "repository", side_effect=AssertionError),
            patch.object(rag_shadow, "predict", side_effect=AssertionError),
        ):
            plan = (await send(c, data))["trial"]
            assert plan["status"] == "READY" and plan["candidate"] == "rerank"
            assert (
                plan["model_digest"] == model["digest"]
                and plan["conditions"] == rules.conditions()
            )
            assert plan["limit"] == 20
            assert not embed.called
            assert (await send(c, data))["trial"] == plan
        ordinary = data | {"archive": False, "trial": None}
        for change in (
            ordinary,
            ordinary | {"rerank_digest": None},
            data | {"rerank_digest": None},
        ):
            assert (await c.post(COMPARE, json=change)).status_code == 409
        replay = action(data, plan)

        async def inspect(batch):
            assert statuses(e) == ["READY", "STARTED"]
            return await fake(batch)

        embed.side_effect = inspect
        outcome = await send(c, replay)
        calls = embed.await_count
        assert calls >= 6
        assert (await send(c, replay))["trial"]["archive_version"] == 1
        assert embed.await_count == calls
        assert statuses(e) == ["READY", "STARTED", "RECORDED"]
        assert outcome["trial"]["verdict"] == "NOT_MET"
        assert outcome["overhead_ms"]["samples"] == 6 - outcome["empty"]
        assert outcome["trial"]["receipt"] == plan["receipt"]
        # Historical aggregates remain readable without the previous active model.
        with patch.object(lab_release, "evidence", side_effect=AssertionError):
            archived = (await c.get(HISTORY)).json()["report"]
        assert archived["trial"] == outcome["trial"]
        assert all(archived[k] == outcome[k] for k in rag_reports.PILOT_FIELDS)
        for (sha,) in e.db.execute(
            "SELECT digest FROM lab_objects WHERE kind IN ('atlas_trial','atlas_evaluation')"
        ):
            text = reg.read(e.root, reg.scope(e, "demo"), sha).decode()
            assert all(
                x not in text
                for x in (
                    "timing.py",
                    "wait_retry",
                    "absentcontrol",
                    outcome["ranking_digest"],
                    outcome["case_digest"],
                    "signature",
                )
            )
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        await pair(e, c, "read")
        assert (await c.get(HISTORY)).status_code == 403


@host
@run
async def test_plan_rejects_drift_before_claim(e):
    async with setup(e) as (c, data, _model, embed):
        for change in (
            {"archive": False},
            {"context_budget": 128},
            {"cases": data["cases"][1:]},
            {"cases": data["cases"][:-1]},
            {"rerank_digest": "f" * 64},
        ):
            assert (await c.post(COMPARE, json=data | change)).status_code == 409
        assert not statuses(e)
        plan = (await send(c, data))["trial"]
        replay = action(data, plan)
        evidence = lab_release.evidence(e, "demo", "rerank")
        with patch.object(
            rag_shadow,
            "admit",
            return_value=(*evidence[:-1], evidence[-1] | {"changed": True}),
        ):
            assert (await c.post(COMPARE, json=replay)).status_code == 409
        e.db.execute(
            "INSERT INTO memory_vectors VALUES(?,?,?)", ("demo", "a" * 64, vector())
        )
        assert (await c.post(COMPARE, json=replay)).status_code == 409
        assert statuses(e) == ["READY"] and not embed.called
        restore = data | {
            "rerank_digest": None,
            "trial": {"action": "recover", "independent": True},
        }
        with patch.object(rag_shadow, "admit", side_effect=AssertionError):
            assert (await send(c, restore))["trial"] == plan
            for change in (
                {"k": 4},
                {"cases": data["cases"][::-1]},
                {"epoch": 3},
                {"rerank_digest": data["rerank_digest"]},
            ):
                assert (await c.post(COMPARE, json=restore | change)).status_code == 409
            assert not embed.called and statuses(e) == ["READY"]
        cancel = action(data, plan, "cancel")
        with patch.object(rag_shadow, "admit", side_effect=AssertionError):
            assert (
                await c.post(COMPARE, json=cancel | {"rerank_digest": None})
            ).status_code == 409
            assert (await send(c, cancel))["trial"]["status"] == "CANCELLED"


@host
@run
async def test_cache_changed_after_claim(e):
    async with setup(e) as (c, data, _model, embed):
        replay = action(data, (await send(c, data))["trial"])
        original = rag_shadow.compare

        async def drift(*args, **kwargs):
            e.db.execute(
                "INSERT INTO memory_vectors VALUES(?,?,?)", ("demo", "a" * 64, vector())
            )
            return await original(*args, **kwargs)

        with patch.object(rag_shadow, "compare", side_effect=drift):
            assert (await c.post(COMPARE, json=replay)).status_code == 409
        assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
        assert not embed.called


@host
@run
async def test_withdrawal_during_archive(e):
    async with setup(e) as (c, data, model, _embed):
        replay = action(data, (await send(c, data))["trial"])
        original = rag_reports.prepare

        async def withdraw(*args, **kwargs):
            obj = await original(*args, **kwargs)
            check = model["evaluation"]
            reg.revoke(e, "demo", check["dataset"], check["version"], check["digest"])
            return obj

        with patch.object(rag_reports, "prepare", side_effect=withdraw) as archive:
            assert (await c.post(COMPARE, json=replay)).status_code == 409
        assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
        archive.assert_awaited_once()
        assert (await c.get(HISTORY)).json()["versions"] == []


def test_decision_and_identical_pool():
    # A ninth candidate can win in the twenty-excerpt experiment, not in eight.
    def case(before, after, labels):
        return SimpleNamespace(
            baseline=lab_rank_driver.side(list(before)),
            candidate=lab_rank_driver.side(list(after)),
            relevance=labels,
        )

    cases = [case("abcdefghz", "zabcdefgh", {"z": 1}) for _ in range(5)]
    report = lab_metrics.compare_rankings(cases, None, None, 5)
    times = lab_metrics.distribution([1] * 5)
    results = {
        "cases": 6,
        "controls": 1,
        "positives": 5,
        "empty": 1,
        "search_ms": lab_metrics.distribution([1] * 6),
        "overhead_ms": times,
        "prediction_ms": times,
        "prediction_thread_cpu_ms": times,
        "coverage": rules.coverage(cases, 5),
        "delta": report["paired_delta"],
        "limited": 0,
        "capped": 0,
    }
    assert results["coverage"]["recovered_refs"] == 5
    assert rules.decision(results)["verdict"] == "REVIEW_REQUIRED"
    for change in (
        {"limited": 1},
        {"capped": 1},
        {"overhead_ms": times | {"p95": 101}},
        {"coverage": results["coverage"] | {"competitive": 1}},
        {"coverage": results["coverage"] | {"ap_losses": 1}},
        {"coverage": results["coverage"] | {"lost_refs": 1}},
    ):
        assert rules.decision(results | change)["verdict"] == "NOT_MET"
    with pytest.raises(ValueError):
        rules.decision(results | {"empty": 2})
    assert rules.coverage([case("abcdefgh", "abcdefgh", {"z": 1})], 5)["complete"] == 0
    assert rules.coverage([case("aab", "baa", {"a": 1, "b": 1})], 1)["lost_refs"] == 1
    with pytest.raises(ValueError):
        rules.coverage([case("aab", "abb", {"a": 1})], 1)


@host
@run
async def test_external_reviewer_rotated_before_claim_and_commit(e):
    async with setup(e) as (c, data, _model, embed):
        plan = (await send(c, data))["trial"]
        replay = action(data, plan)
        original = lab_release.reviewer
        rotated = False

        def key(ns):
            return bytes(32) if rotated else original(ns)

        prepare = rag_shadow.prepare

        async def change_before_claim(*args):
            nonlocal rotated
            plan = await prepare(*args)
            rotated = True
            return plan

        with patch.object(lab_release, "reviewer", side_effect=key):
            with patch.object(rag_shadow, "prepare", side_effect=change_before_claim):
                assert (await c.post(COMPARE, json=replay)).status_code == 409
            assert not embed.called and statuses(e) == ["READY"]
            rotated = False
            verify = rag_shadow.verify_model
            calls = 0

            def change_after_check(*args):
                nonlocal calls, rotated
                verify(*args)
                calls += 1
                if calls == 2:
                    rotated = True

            with patch.object(
                rag_shadow, "verify_model", side_effect=change_after_check
            ):
                assert (await c.post(COMPARE, json=replay)).status_code == 409
            assert rotated and statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
            assert (await c.get(HISTORY)).json()["versions"] == []


@host
@run
async def test_grant_expired_between_validation_and_claim(e):
    async with setup(e) as (c, data, _model, embed):
        plan = (await send(c, data))["trial"]
        replay = action(data, plan)
        expires = lab_release.evidence(e, "demo", "rerank")[2]["expires"]
        original = rag_shadow.prepare
        clock = SimpleNamespace(time=reg.time.time)

        async def change(*args):
            result = await original(*args)
            clock.time = lambda: expires + 1
            return result

        with (
            patch.object(rag_shadow, "prepare", side_effect=change),
            patch.object(reg, "time", clock),
        ):
            assert (await c.post(COMPARE, json=replay)).status_code == 409
        assert statuses(e) == ["READY"] and not embed.called
