"""Prospective paired series on temporary repositories and a synthetic HTTP peer."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from worker import lab_api, lab_backup, rag_trial
from worker import lab_registry as reg
from worker import strata_mode as sm
from worker import strata_pair as pair
from worker import strata_series as series
from worker.center import ORIGIN, app_for
from worker.store import Store

from .test_strata_pair import EMPTY, GOOD, Peer, operation, submit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def stage(e, op, session, count, previous=None):
    return await pair.evaluate(
        e, op, lambda: None, lambda: True, draft=(session, count, previous)
    )


async def seal(e, *ops):
    session = {}
    state = {}
    for op in ops:
        state = await stage(e, op, session, len(ops), state.get("draft"))
    assert not session
    return state


async def execute(e, peer, op, state, connected=lambda: True):
    with patch.object(sm, "command", side_effect=peer.command):
        return await pair.evaluate(
            e, op, lambda: None, connected, manifest=state["digest"]
        )


def view(e, state):
    return series.report(e, reg.scope(e, "demo"), state["key"])


def second(e, **kwargs):
    return operation(
        e,
        **({"position": 1, "id": "second", "query": "SQLite WAL для истории"} | kwargs),
    )


@host
@run
async def test_seal_order_commitments_authority_and_replay(e):
    peer = Peer(e)
    a, b = operation(e), second(e)
    sealed = await seal(e, a, b)
    assert len(sealed["key"]) == 32 and len(sealed["digest"]) == 64
    assert (await seal(e, a, b)) == sealed
    assert view(e, sealed)["missing"] == 2
    assert lab_api.view(e, "demo")["strata_series"][0]["key"] == sealed["key"]
    assert not peer.endpoints
    with pytest.raises(ValueError):
        await submit(e, peer, a)
    with pytest.raises(ValueError):
        await execute(e, peer, a, {"digest": "f" * 64})
    with pytest.raises(ValueError):
        await seal(e, a)
    with pytest.raises(ValueError):
        await seal(e, operation(e, series="b" * 32))
    with pytest.raises(ValueError, match="reserved"):
        rag_trial.guard_exploration(
            e, "demo", SimpleNamespace(cases=[b], calibration=[]), (None, str(e.cwd))
        )
    assert not peer.endpoints
    first = await execute(e, peer, a, sealed)
    assert first["order"] == ["none", "high"]
    changed = second(e, expected=b.expected.model_dump() | {"answers": ["changed"]})
    for bad in (
        changed,
        second(e, position=0),
        second(e, query="SQLite"),
        second(e, id="other"),
    ):
        with pytest.raises(ValueError, match="outside plan"):
            await execute(e, peer, bad, sealed)
    with pytest.raises(ValueError):
        await seal(e, a, changed)
    with (
        patch.object(rag_trial, "methodology", return_value="changed"),
        pytest.raises(ValueError),
    ):
        await execute(e, peer, b, sealed)
    assert (await execute(e, peer, a, sealed))["cached"]
    assert peer.posts == 2
    info = view(e, sealed)
    assert info["paired"] == info["missing"] == 1 and not info["complete"]
    assert info["first"]["exact_p"] is None
    peer.responses = [[], GOOD, EMPTY]
    await execute(e, peer, b, sealed)
    info = view(e, sealed)
    assert info["complete"] and info["first_high"] == 1 and info["paired"] == 2
    assert (
        info["first"]["neither"] == info["final"]["wins"] == 1
        and info["final"]["delta"] == 0.5
    )
    assert info["matched"]["measured"] == 2
    assert info["matched"]["high"]["input_tokens"] == 30
    assert info["spend"]["high"]["corrections"] == 1
    assert info["first"]["exact_p"] is None
    ns = reg.scope(e, "demo")
    raw = reg.regular(reg.path_for(e.root, ns, sealed["digest"], create=False), 32768)
    for word in ("SQLite", "hidden-oracle", "decisions.md", a.revision, a.series):
        assert word not in raw.decode() + str(info)
    with pytest.raises(ValueError):
        series.report(e, "0" * 64, sealed["key"])
    e.db.execute(
        "DELETE FROM lab_holdouts WHERE scope=? AND trial=?", (ns, sealed["key"])
    )
    with pytest.raises(ValueError):
        view(e, sealed)
    with pytest.raises(ValueError):
        await execute(e, peer, a, sealed)
    assert peer.posts == 5


@host
@run
async def test_abandoned_duplicate_stale_and_exposed(e):
    peer = Peer(e)
    a, b = operation(e), second(e)
    for bad in [
        second(e, id=a.id),
        second(e, query="  SQLITE  для истории"),
        second(e, series="b" * 32),
    ]:
        with pytest.raises(ValueError):
            await seal(e, a, bad)
    session = {}
    draft = (await stage(e, a, session, 2))["draft"]
    with pytest.raises(ValueError):
        await stage(e, b, {}, 2, draft)
    session["strata_draft"]["until"] = 0
    with pytest.raises(ValueError):
        await stage(e, b, session, 2, draft)
    with pytest.raises(ValueError):
        await stage(e, b, session, 2, draft)
    assert not peer.endpoints and not series.listing(e, reg.scope(e, "demo"))
    await submit(e, peer, second(e, position=49, query="unknowny"))
    with pytest.raises(ValueError):
        await seal(e, a, b)
    assert not peer.endpoints


@host
@run
async def test_coverage_empty_controls_and_interruption(e):
    peer = Peer(e)
    a = operation(e, query="unknownx")
    b = second(
        e, query="unknowny", expected={"no_answer": True, "answers": [], "required": []}
    )
    c = operation(e, id="third", position=2)
    s = await seal(e, a, b, c)
    await execute(e, peer, a, s)
    await execute(e, peer, b, s)
    assert not peer.endpoints
    with pytest.raises(ValueError):
        await execute(e, peer, c, s, lambda: not peer.posts)
    info = view(e, s)
    assert (
        info["miss"] == info["empty_control"] == info["interrupted"] == 1
        and not info["complete"]
    )
    assert info["paired"] == 0 and info["matched"]["none"]["ms"] is None
    assert info["spend"]["none"]["posts"] == 1 and info["first"]["delta"] is None
    store = Store(e.cfg, read_only=True)
    try:
        assert series.report(store, reg.scope(e, "demo"), s["key"]) == info
    finally:
        store.db.close()
    with pytest.raises(ValueError):
        await execute(e, peer, c, s)
    assert peer.posts == 1
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        lab_backup.restrict_restored(e, dst)
        lab_backup.verify(dst)
        ns = reg.scope(e, "demo")
        assert not series.listing(dst, ns)
        with pytest.raises(ValueError):
            series.report(dst, ns, s["key"])
    finally:
        dst.db.close()


@host
@run
async def test_api_control_required_and_summary(e):
    peer = Peer(e)
    a, b = operation(e), second(e)
    summary = ""
    url = "/api/lab/demo/strata-prepare/2"
    async with httpx.AsyncClient(
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
        transport=httpx.ASGITransport(app=app_for(e)),
    ) as client:
        for role in ("control", "read"):
            client.cookies.clear()
            code = (await client.post("/api/session", json={})).json()["code"]
            e.pair({"role": role, "code": code})
            client.headers.pop("x-csrf", None)
            assert (await client.post(url, json=a.model_dump())).status_code == 403
            if role == "read":
                assert (await client.get(summary)).status_code == 403
                continue
            client.headers["x-csrf"] = (
                await client.post("/api/session", json={})
            ).json()["csrf"]
            draft = (await client.post(url, json=a.model_dump())).json()["draft"]
            assert draft not in (await client.post("/api/session", json={})).text
            seal_response = await client.post(
                url, json=b.model_dump(), headers={"x-strata-draft": draft}
            )
            assert seal_response.status_code == 200
            s = seal_response.json()
            summary = "/api/lab/demo/strata-summary/" + s["key"]
            assert (await client.get(summary)).json()["missing"] == 2
            assert not peer.endpoints
            with patch.object(sm, "command", side_effect=peer.command):
                res = await client.post(
                    "/api/lab/demo/strata-pair",
                    json=a.model_dump(),
                    headers={"x-strata-plan": s["digest"]},
                )
                assert res.status_code == 200
            info = (await client.get(summary)).json()
            assert info["paired"] == 1 and "SQLite" not in json.dumps(info)
            assert peer.posts == 2


def test_paired_statistics_and_common_cost_denominator():
    hit = {"outcome": "EXACT", "input_tokens": 10, "output_tokens": 5, "ms": 3}
    miss = hit | {"outcome": "VALUE_MISMATCH"}
    win = {"none": [miss], "high": [hit]}
    loss = {"none": [hit], "high": [miss]}
    tie = {"none": [hit], "high": [hit]}
    batch = [win] * 8 + [loss] * 2 + [tie] * 20
    first = series.score(batch, 0, True)
    assert first["exact_p"] == 0.109375 and first["delta"] == 0.2
    assert first["wilson95"]["none"][0] < 22 / 30 < first["wilson95"]["none"][1]
    assert series.score([win] * 6 + [tie] * 24, 0, True)["exact_p"] == 0.03125
    assert series.score(batch, 0, False)["exact_p"] is None
    assert series.score(batch, -1, True)["exact_p"] is None
    assert series.score(batch[:29], 0, True)["exact_p"] is None
    expense = series.matched_cost([win, {"none": [hit], "high": [{"ms": 2}, hit]}])
    assert (
        expense["measured"] == 1
        and expense["none"]["input_tokens"] == expense["high"]["input_tokens"] == 10
    )
    assert expense["high"]["ms"] == 8 and expense["none"]["ms"] == 6


@host
@run
async def test_exploration_race(e):
    peer = Peer(e)
    a = operation(e)
    exposure = SimpleNamespace(trial=None, cases=[a], calibration=[])
    async with rag_trial.session(e, "demo", exposure, (None, str(e.cwd))):
        with pytest.raises(ValueError, match="busy"):
            await seal(e, a)
    with pytest.raises(ValueError, match="exposed"):
        await seal(e, a)
    assert not peer.endpoints


@host
@run
async def test_tampering_disables_inference_without_hiding_signed_costs(e):
    peer = Peer(e)
    a = operation(e, expected={"no_answer": True, "answers": [], "required": []})
    peer.responses = [EMPTY, GOOD]
    s = await seal(e, a)
    await execute(e, peer, a, s)
    info = view(e, s)
    assert info["controls"] == info["refusals"]["first"]["losses"] == 1
    e.db.execute(
        """UPDATE lab_objects SET body=json_set(body,'$.result.receipt','forged') WHERE kind='strata_pair'"""
    )
    invalid = view(e, s)
    assert (
        invalid["invalid"] == 1 and not invalid["complete"] and invalid["paired"] == 0
    )
    assert invalid["spend"] == info["spend"]
    e.db.execute(
        """UPDATE lab_objects SET body=json_set(body,'$.ledger_tag','forged') WHERE kind='strata_pair'"""
    )
    assert view(e, s)["spend"]["high"]["posts"] == 0


@host
@run
async def test_resume_only_untouched_cases(e):
    peer = Peer(e)
    a = operation(e)
    b = second(e, query="unknowny")
    s = await seal(e, a, b)
    with pytest.raises(ValueError):
        await execute(e, peer, a, s, lambda: not peer.posts)
    assert view(e, s)["positions"] == ["interrupted", "missing"]
    assert s == await seal(e, a, b)
    await execute(e, peer, b, s)
    assert view(e, s)["positions"] == ["interrupted", "miss"]
    assert peer.posts == 1


@host
def test_full_manifest_and_early_stopping(e):
    # This fixture includes 50 preflights and 100 mocked adapter calls with
    # actual isolated git reads. Keep the 30s single-case limit elsewhere.
    asyncio.run(asyncio.wait_for(full_manifest(e), 120))


async def full_manifest(e):
    peer = Peer(e)
    ops = [
        operation(e, id=f"test{i}", position=i, query=f"SQLite для истории номер {i}")
        for i in range(50)
    ]
    plan = await seal(e, *ops)
    assert not peer.endpoints
    for i, op in enumerate(ops):
        if i == 30:
            partial = view(e, plan)
            assert partial["paired"] == 30 and partial["missing"] == 20
            assert partial["first"]["exact_p"] is None
        # Six scripted wins, balanced with respect to presentation order.
        if i < 6:
            peer.responses = [GOOD, EMPTY] if i % 2 else [EMPTY, GOOD]
        await execute(e, peer, op, plan)
    report = view(e, plan)
    assert report["complete"] and report["paired"] == 50 and peer.posts == 100
    assert report["first"]["exact_p"] == 0.03125 and report["first_high"] == 25
    assert report["first"]["outcomes"]["none"] == {"EXACT": 44, "REFUSED": 6}
    assert (
        report["matched"]["measured"] == 50
        and report["matched"]["high"]["latency"]["samples"] == 50
    )
