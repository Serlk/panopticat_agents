"""Private, synthetic regression cases. No encoder or provider outside the fixture."""

import hashlib
import json
from unittest.mock import patch

import httpx
import pytest
from worker import local_order, memory
from worker import skill_duplicates as dup
from worker import skill_library as lib
from worker import skill_pair_metrics as metrics
from worker.center import ORIGIN, app_for

from .test_profiles import put
from .test_skill_library import encoder, pair, scan, skill
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def cohort(e):
    _, _, first, second = pair(e)
    e.cfg.codex_supervision = False
    last = skill(e, "demo", "also", "Verify project test behavior")
    put(e, version=1, text='[skills]\nshared=["alpha","also"]')
    return first, second, last


def sample(files):
    a, b, c = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    return metrics.Sample(
        independent=True,
        rights_verified=True,
        cases=[
            metrics.Label(a=a, b=b, similar=True),
            metrics.Label(a=c, b=b, similar=False),
        ],
    )


@run
async def test_real_sweep_bitsets_no_second_model_or_project_crossover(e):
    files = cohort(e)
    calls = await scan(e)
    snap = metrics.current(e)
    assert snap and not e.all() and calls.await_count == 2
    assert snap.summary() == {
        "queue_ms": snap.queue_ms,
        "checked_at": snap.checked_at,
        "skills": 3,
        "vectors": 2,
        "passed": 3,
        "shortlisted": 3,
        "threshold": 0.88,
    }
    assert "PRIVATE_BODY" not in repr(snap) and "Review expected" not in repr(snap)
    assert lib.catalog_page(e)["prefilter"] == snap.summary()
    assert lib.catalog_page(e, "demo")["prefilter"] is None
    assert lib.catalog_page(e, after="demo")["prefilter"] is None
    original = e.providers.read(dup.STATE)
    with patch.object(memory, "embed", side_effect=AssertionError):
        report = await metrics.evaluate(e, sample(files), snap.checked_at)
    assert (
        report["filter"]
        == report["shortlist"]
        == {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "recall": 1.0}
    )
    assert not e.all() and original == e.providers.read(dup.STATE)
    assert "demo" not in json.dumps(report)
    dup.configure(e, False)
    assert not metrics.current(e)
    dup.configure(e, True)
    assert not metrics.current(e)


@run
async def test_only_exact_and_singleton_skip_npu(e):
    _, _, _, other = pair(e)
    other.unlink()
    skill(e, "next", "alpha", "Verify project test behavior")
    put(e, pid="next", version=1, text='[skills]\nshared=["alpha"]')
    assert not (await scan(e)).called
    assert dup.visible(e, None)[0]["method"] == "EXACT" and not metrics.current(e)
    e.providers.save(dup.STATE, next_at=0)
    put(e, pid="next", version=2, text="[skills]\nshared=[]")
    assert not (await scan(e)).called
    assert not dup.visible(e, None) and not metrics.current(e)


@run
async def test_different_projects_share_no_embeddings_even_with_identical_input(e):
    _, _, _, b = pair(e)
    e.cfg.codex_supervision = False
    b.write_text(b.read_text().replace("Review expected", "Verify project"))
    calls = await scan(e)
    assert (
        calls.await_count == 2 and calls.await_args_list[0] == calls.await_args_list[1]
    )
    assert metrics.current(e).vectors == 2


@run
async def test_previous_project_changes_during_second_group_fail_closed(e):
    _, _, a, _ = pair(e)

    async def changed(rows):
        if "Review expected" in rows[0]["text"]:
            a.write_text(a.read_text() + "changed")
        return await encoder(rows)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=changed),
    ):
        await dup.cycle(e)
    assert dup.status(e)["state"] == "ERROR" and not metrics.current(e) and not e.all()


@run
async def test_invalid_or_partial_output_is_not_a_negative(e):
    pair(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", return_value=[b"bad"]),
    ):
        await dup.cycle(e)
    assert dup.status(e)["state"] == "LOCAL"
    assert not e.all() and metrics.current(e) is None


@run
async def test_actual_rank_misses_threshold_rounding_cap_and_reversed_labels(e):
    files = cohort(e)
    await scan(e)
    actual = metrics.current(e)
    records = [["demo", f"a{i}", f"{i:064x}", "shared", "pin"] for i in range(8)]
    rows = [(r, [1.0, 0.0]) for r in records[:7]]
    # Would round to 0.88 but must not pass the raw filter.
    rows.append((records[7], [0.879999, (1 - 0.879999**2) ** 0.5]))
    test = metrics.Evidence(
        actual.generation, actual.checked_at, records, 8, dup.MIN_SCORE
    )
    selected = dup.compare(rows, evidence=test)
    assert selected == dup.compare(rows)
    assert test.summary()["passed"] == 21 and len(selected) == 16
    assert all(dup.compare([rows[i], rows[7]]) == [] for i in range(7))

    def label(i, j, similar=True):
        return metrics.Label(a=records[i][2], b=records[j][2], similar=similar)

    labels = metrics.Sample(
        independent=True,
        rights_verified=True,
        cases=[label(1, 0), label(5, 6), label(7, 0), label(7, 1, False)],
    )
    e.skill_prefilter = test
    with patch.object(dup, "validate_records"):
        report = await metrics.evaluate(e, labels, actual.checked_at)
        assert report["filter"]["tp"] == 2 and report["shortlist"]["tp"] == 1
        assert report["filter"]["fn"] == report["lost_to_cap"] == 1
        assert report["shortlist"]["recall"] == 1 / 3
        labels.cases = [label(7, 0), label(7, 1, False)]
        assert (await metrics.evaluate(e, labels, actual.checked_at))["filter"][
            "precision"
        ] is None
        test.scopes[records[7][2]] = {"kimi"}
        with pytest.raises(ValueError):
            await metrics.evaluate(e, labels, actual.checked_at)
    assert files


@run
async def test_check_both_labels_scope_and_version(e):
    files = cohort(e)
    await scan(e)
    labels = sample(files)
    stamp = metrics.current(e).checked_at
    x, y = labels.cases
    for changes in [
        {"independent": False},
        {"rights_verified": False},
        {"cases": [x, x.model_copy(update={"a": x.b, "b": x.a, "similar": False})]},
        {"cases": [x, y.model_copy(update={"similar": True})]},
        {"cases": [x, y.model_copy(update={"a": y.b})]},
        {"cases": [x, y.model_copy(update={"b": "e" * 64})]},
    ]:
        with pytest.raises(ValueError):
            await metrics.evaluate(e, labels.model_copy(update=changes), stamp)
    with pytest.raises(ValueError):
        await metrics.evaluate(e, labels, stamp - 1)
    files[0].write_text(files[0].read_text() + "later")
    with pytest.raises(ValueError):
        await metrics.evaluate(e, labels, stamp)


@run
async def test_http_global_control_only_csrf_and_no_new_requests(e):
    files = cohort(e)
    await scan(e)
    body = {
        "action": "evaluate",
        "sample": sample(files).model_dump(),
        "checked_at": metrics.current(e).checked_at,
    }
    url = "/api/skill-library"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        for role in ["read", "control"]:
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            assert (await c.post(url, json=body)).status_code == 403
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                "csrf"
            ] or "invalid"
            reply = await c.post(url, json=body)
            assert reply.status_code == (200 if role == "control" else 403)
        assert reply.json()["filter"]["precision"] == 0.5
        for changes in [
            {"action": "configure", "enabled": True},
            {"project": "demo"},
            {"after": "demo"},
            {"checked_at": None},
        ]:
            assert (await c.post(url, json=body | changes)).status_code == 409
        assert (
            await c.post(
                url, json=body | {"sample": body["sample"] | {"independent": 1}}
            )
        ).status_code == 422
    assert not e.all()


@run
async def test_validation_cannot_interleave_project_mutations(e):
    import asyncio

    files = cohort(e)
    await scan(e)
    snap = metrics.current(e)
    original = dup.validated_index
    sequence = []

    def record(*args):
        sequence.append(args[1])
        if len(sequence) == 1:
            asyncio.get_running_loop().call_soon(sequence.append, "next callback")
        return original(*args)

    with patch.object(dup, "validated_index", side_effect=record):
        await metrics.evaluate(e, sample(files), snap.checked_at)
        await asyncio.sleep(0)
    assert sequence == ["demo", "next", "next callback"]


@run
async def test_maximum_sample_fits_control_body_limit(e):
    from itertools import combinations

    cohort(e)
    names = [f"skill-{n}" for n in range(11)]
    files = [skill(e, "demo", name) for name in names]
    put(e, version=2, text="[skills]\nshared=" + json.dumps(names))
    calls = await scan(e)
    assert sum(len(call.args[0]) for call in calls.await_args_list) == 2
    hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    cases = [
        {"a": a, "b": b, "similar": i == 0}
        for i, (a, b) in enumerate(combinations(hashes, 2))
    ]
    url = "/api/skill-library"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        reg = (await c.post("/api/session", json={})).json()
        e.pair({"code": reg["code"], "role": "control"})
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        for count, expected in [(48, 200), (49, 422)]:
            data = {
                "action": "evaluate",
                "sample": {
                    "cases": cases[:count],
                    "rights_verified": True,
                    "independent": True,
                },
                "checked_at": metrics.current(e).checked_at,
            }
            response = await c.post(url, json=data)
            assert response.status_code == expected
            if count == 48:
                assert response.json()["cases"] == 48
