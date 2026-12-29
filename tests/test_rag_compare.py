"""No production state, provider or real device. The hardware pilot is opt-in."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from worker import atlas, briefing, local_order, memory, postings
from worker import rag_compare as rc
from worker.center import ORIGIN, app_for

from .test_atlas import setup
from .test_file_view import commit
from .test_memory import vector
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def init(e):
    setup(e)
    (e.cwd / "timing.py").write_text("def wait_retry(): pass\ndef retry_delay(): pass")
    commit(e.cwd)
    (e.cwd / "untracked.md").write_text("do not index")
    await atlas.refresh(e, "demo")
    e.db.execute(
        "UPDATE rag_units SET vector=CASE WHEN path='timing.py' THEN ? ELSE ? END",
        (vector(), vector(False)),
    )
    rev = memory.head(memory.scope(e, "demo", False)[2])
    return rc.Sample(
        revision=rev,
        epoch=0,
        k=3,
        cases=[
            rc.Question(query="wait_retry", relevance={"timing.py": 3}),
            rc.Question(query="add", relevance={"app.py": 3, "test_app.py": 1}),
        ],
    )


async def fake(batch):
    return [vector(r["text"] == "wait_retry") for r in batch]


def replay(e, op):
    return rc.run(e, "demo", op, lambda: None)


@host
@run
async def test_real_lookup_and_replay(e):
    op = await init(e)
    pin = memory.scope(e, "demo", False)[0]
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=AsyncMock(side_effect=fake)) as calls,
    ):
        report = await replay(e, op)
        again = await replay(e, op)
        assert calls.await_count == 2 and all(
            len(c.args[0]) == 2 for c in calls.await_args_list
        )
        assert (
            report["snapshot"] == again["snapshot"]
            and report["ranking_digest"] == again["ranking_digest"]
        )
        assert set(report["arms"]) == set(rc.ARMS)
        assert report["fts"] == postings.available(e.db)
        assert report["arms"]["current"]["scores"]["mrr"] == 1
        for arm in report["arms"].values():
            assert arm["measurements"]["latency_ms"]["samples"] == 2
            assert arm["measurements"]["npu_ms"]["samples"] == 0
            assert 0 <= arm["duplicate_positions"] < arm["returned_positions"]
        assert "wait_retry" not in repr(report) and "timing.py" not in repr(report)
        for q in op.cases:
            real = await briefing.lookup(e, "demo", q.query, "context", True, op.k)
            vec = memory.unpack(vector(q.query == "wait_retry"))
            with rc.snapshot(e.root) as db:
                reproduced, _ = rc.rank(db, "demo", q.query, vec, "current", op.k)
            assert reproduced == real["untrusted_matches"]
        assert rc.verify(e.root, "demo", pin, op)["snapshot"] == report["snapshot"]
        assert (e.cwd / "untracked.md").read_text() == "do not index"
        with patch.object(postings, "available", return_value=False):
            fallback = await replay(e, op)
            assert (
                not fallback["fts"]
                and fallback["ranking_digest"] == report["ranking_digest"]
            )


@host
@run
async def test_refuse_before_inference(e):
    op = await init(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=AsyncMock()) as calls,
    ):
        for query, path in [
            ("other", "untracked.md"),
            ("prefix", "../app.py"),
            ("add", "app.py"),
            ("password=synthetic-fixture", "app.py"),
        ]:
            x = op.model_copy(deep=True)
            x.cases[0] = rc.Question(query=query, relevance={path: 1})
            with pytest.raises(ValueError):
                await replay(e, x)
        for fields in ({"epoch": 1}, {"revision": "f" * 40}):
            with pytest.raises(ValueError):
                await replay(e, op.model_copy(update=fields))
        e.db.execute("UPDATE rag_units SET vector=NULL WHERE path='app.py'")
        with pytest.raises(ValueError):
            await replay(e, op)
        e.db.execute(
            "UPDATE rag_units SET vector=? WHERE path='app.py'", (bytes(1024),)
        )
        with pytest.raises(ValueError):
            await replay(e, op)
        calls.assert_not_awaited()


@host
@run
async def test_changes_during_capture(e):
    op = await init(e)

    def replace_one(batch):
        e.db.execute("UPDATE rag_units SET vector=? WHERE path='app.py'", (vector(),))
        return [vector()] * len(batch)

    def change_git(batch):
        (e.cwd / "extra.md").write_text("new input")
        commit(e.cwd)
        return [vector()] * len(batch)

    with patch.object(local_order, "present", return_value=True):
        for fn in (replace_one, change_git):
            with (
                patch.object(memory, "embed", new=AsyncMock(side_effect=fn)),
                pytest.raises(ValueError),
            ):
                await replay(e, op)
            assert not e.rag_comparing


@host
@run
async def test_busy_and_cancellation(e):
    op = await init(e)
    started = asyncio.Event()

    async def hold(batch):
        started.set()
        await asyncio.Event().wait()

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=hold),
    ):
        task = asyncio.create_task(replay(e, op))
        await asyncio.wait_for(started.wait(), 5)
        with pytest.raises(ValueError, match="active comparison"):
            await replay(e, op)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not e.rag_comparing


@host
@run
async def test_owner_only_and_privacy(e):
    op = await init(e)
    url = "/api/index/demo/compare"
    data = op.model_dump() | {"confirmed": True, "owner_judgments": True}
    app = app_for(e)
    async with httpx.AsyncClient(
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
        transport=httpx.ASGITransport(app=app),
    ) as client:
        for role in ("read", "control"):
            client.cookies.clear()
            reg = (await client.post("/api/session", json={})).json()
            e.pair({"role": role, "code": reg["code"]})
            assert (await client.post(url, json=data)).status_code == 403
        client.headers["x-csrf"] = (await client.post("/api/session", json={})).json()[
            "csrf"
        ]
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=fake) as calls,
        ):
            for patch_data in (
                {"owner_judgments": False},
                {"confirmed": False},
                {"provenance": {"rights_verified": False}},
                {"k": 0},
                {"unexpected": "hidden"},
            ):
                result = await client.post(url, json=data | patch_data)
                assert result.status_code == 409 and "timing.py" not in result.text
            calls.assert_not_awaited()
            result = await client.post(url, json=data)
            assert result.is_success and result.json()["case_digest"] == rc.labels(op)
            assert calls.await_count == 1
        events = [
            x for x in e.events() if x["event_type"] == "MODEL_EVALUATION_COMPLETED"
        ]
        assert (
            len(events) == 1
            and "wait_retry" not in json.dumps(events)
            and "timing.py" not in result.text
        )


@host
@run
async def test_skipped_and_other_project(e):
    op = await init(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake),
    ):
        e.db.execute("UPDATE rag_units SET vector=X'' WHERE path='app.py'")
        first = await replay(e, op)
        assert first["skipped"] == 1 and first["encoded"] == first["units"] - 1
        e.db.execute(
            """INSERT INTO rag_units SELECT 'another',path,seq,kind,line,last,symbol,refs,keywords,digest,? FROM rag_units WHERE project='demo'""",
            (vector(),),
        )
        second = await replay(e, op)
        assert (
            first["snapshot"] == second["snapshot"]
            and first["ranking_digest"] == second["ranking_digest"]
        )
        e.db.execute("UPDATE rag_units SET vector=X'' WHERE project='demo'")
        with pytest.raises(ValueError):
            await replay(e, op)


@host
@run
async def test_disconnect(e):
    op = await init(e)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hold(batch):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def disconnected(request):
        await started.wait()
        return True

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=hold),
        patch.object(rc.Request, "is_disconnected", disconnected),
    ):
        app = app_for(e)
        async with httpx.AsyncClient(
            base_url=ORIGIN,
            headers={"origin": ORIGIN},
            transport=httpx.ASGITransport(app=app),
        ) as client:
            reg = (await client.post("/api/session", json={})).json()
            e.pair({"role": "control", "code": reg["code"]})
            client.headers["x-csrf"] = (
                await client.post("/api/session", json={})
            ).json()["csrf"]
            r = await client.post(
                "/api/index/demo/compare",
                json=op.model_dump() | {"confirmed": True, "owner_judgments": True},
            )
            assert r.status_code == 409 and cancelled.is_set()
            assert not e.rag_comparing and not any(
                ev["event_type"] == "MODEL_EVALUATION_COMPLETED" for ev in e.events()
            )


@host
@run
async def test_repeated_references_keep_position(e):
    op = await init(e)
    results = [{"path": "app.py"}, {"path": "app.py"}, {"path": "timing.py"}]
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake),
        patch.object(rc, "rank", return_value=(results, False)),
    ):
        report = await replay(e, op)
        for arm in report["arms"].values():
            assert arm["duplicate_positions"] == 2
            assert arm["scores"]["mrr"] == pytest.approx((1 / 3 + 1) / 2)


@host
@run
async def test_negative_controls_and_no_credit_for_noise(e):
    op = await init(e)

    async def independent_vectors(batch):
        import math
        import struct

        return [
            vector(),
            vector(False),
            struct.pack("<256f", 0.4, 0, math.sqrt(0.84), *([0.0] * 253)),
        ]

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=independent_vectors) as model,
    ):
        op.cases.append(
            rc.Question(query="no_matching_literal", no_answer=True, relevance={})
        )
        e.db.execute(
            "UPDATE rag_units SET vector=? WHERE path='timing.py' AND seq=(SELECT max(seq) FROM rag_units WHERE path='timing.py')",
            (vector(False),),
        )
        report = await replay(e, op)
        assert report["controls"] == 1 and report["positives"] == 2
        assert report["arms"]["vector"]["false_hit_rate"] == 1
        assert report["arms"]["current"]["false_hits"] == 0
        assert report["arms"]["expand"]["false_hits"] == 1
        assert (
            report["arms"]["current"]["measurements"]["context_bytes"]["samples"] == 2
        )
        assert report["arms"]["expand"]["control_bytes"]["samples"] == 1
        op.cases[0].no_answer = True
        with pytest.raises(ValueError):
            await replay(e, op)
        assert model.await_count == 1
