"""Paired cache trials. No production data, service or hardware required."""

import asyncio
import json
from unittest.mock import patch

import pytest
from worker import cache_trial as ct
from worker import embedding_profiles as ep
from worker import memory, semantic

from .test_memory import fake, setup
from .test_rag_reports import client, pair
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

API = "/api/semantic/demo"
CONTROL = API + "/cache"


def test_lru_absolute_ttl_area_and_duplicate_rows():
    arm = ct.Arm(2, 10, 0)
    missing = arm.lookup(["a", "a", "b"], 0)
    assert missing == ("a", "b") and arm.misses == 2 and arm.hits == 0
    arm.fill(missing, 1)
    assert not arm.lookup(["a", "a"], 3)
    arm.fill(arm.lookup(["c"], 4), 4)
    assert arm.evictions == 1 and list(arm.entries) == ["a", "c"]
    assert arm.lookup(["a", "c"], 11) == ("a",)
    assert arm.view(15)["entry_seconds"] == 23
    assert arm.complete == 1 and arm.hits == 3


def test_overlapping_lookups_and_completion_order():
    trial = ct.Trial((), "ttl", 0)
    first = trial.begin(["x", "x"], 0, 0)
    second = trial.begin(["x"], 0, 1)
    assert trial.pending == 2 and trial.base.misses == 2
    trial.settle(second, False, 4)
    trial.settle(first, False, 7)
    trial.settle(trial.begin(["x"], 1, 66), False, 66)
    trial.settle(trial.begin(["x"], 1, 67), False, 67)
    trial.close(70)
    view = trial.view(120)
    assert view["baseline"]["hits"] == 2 and view["challenger"]["hits"] == 1
    assert view["lost"] == 1 and view["verdict"] == "REGRESSION"
    assert view["elapsed"] == 70 and not trial.secret and not trial.base.entries
    assert trial.view(250) == view and trial.begin(["x"], 1, 250) is None


def test_paired_criteria_and_limit():
    trial = ct.Trial((), "capacity", 0)
    for i in range(ct.LIMIT):
        packet = trial.begin([i * 2, i * 2 + 1], 0, i)
        trial.settle(packet, False, i)
    assert trial.begin(["too late"], 0, 129) is None
    trial.close(130)
    view = trial.view(130)
    assert view["baseline"]["peak"] == 240 and view["challenger"]["peak"] == 192
    assert view["verdict"] == "NO_REUSE" and view["lost"] == 0
    # Keep one common key hot while reducing capacity for the cold tail.
    trial = ct.Trial((), "capacity", 0)
    for i in range(110):
        trial.settle(trial.begin(["hot", 2 * i, 2 * i + 1], 0, i), False, i)
    trial.close(111)
    view = trial.view(111)
    assert view["verdict"] == "REVIEW_SAMPLE" and view["lost"] == 0
    # Extra misses at any point are a regression, even with lower peak.
    trial = ct.Trial((), "capacity", 0)
    for i in [*range(100), 0]:
        trial.settle(trial.begin([i * 2, i * 2 + 1], 0, 0), False, 0)
    trial.close(1)
    assert trial.view(1)["verdict"] == "REGRESSION" and trial.lost == 2


@pytest.mark.parametrize(
    "failed,verdict", [(False, "NO_REDUCTION"), (True, "INCOMPLETE")]
)
def test_no_automatic_winner(failed, verdict):
    trial = ct.Trial((), "ttl", 0)
    for i in range(ct.MINIMUM):
        trial.settle(trial.begin([1], 1, i), failed, i)
    trial.close(21)
    assert trial.view(22)["verdict"] == verdict


def state(e):
    setup(e)
    pin, _, git, _ = memory.scope(e, "demo", False)
    rev = memory.head(git)
    return pin, rev


def command(view, rev, action="start"):
    return {
        "generation": view["generation"],
        "revision": rev,
        "action": action,
        "confirmed": True,
    } | ({"candidate": "capacity"} if action == "start" else {})


def change(e, pin, rev, action="start"):
    state = ct.snapshot(e, "demo", pin, rev)
    return ct.change(e, "demo", pin, ct.Change(**command(state, rev, action)))


@host
@run
async def test_real_cache_cold_shadow_scope_and_no_payload(e):
    pin, rev = state(e)
    private = "private variable"

    async def lookup(scope="panel", profile="generic"):
        return await memory.cached_embed(
            e,
            "demo",
            pin,
            rev,
            private,
            [{"task": "document", "text": "sensitive test input"}] * 2,
            scope=scope,
            profile=ep.CATALOG[profile],
        )

    with patch.object(memory, "embed", side_effect=fake) as encoder:
        original = await lookup()
        start = change(e, pin, rev)
        assert not start["trial"]["requests"]
        initial = dict(e.query_vectors)
        assert (await lookup())[1] and (await lookup())[1]
        assert initial == e.query_vectors and encoder.await_count == 1
        await lookup(profile="documentation")
        for other in ("client:codex", "mcp", "launcher", "shadow:kimi", "panel:kimi"):
            await lookup(other)
        report = ct.snapshot(e, "demo", pin, rev)
        trial = report["trial"]
        assert (
            trial["requests"] == 3 and trial["rows"] == 9 and trial["actual_hits"] == 6
        )
        assert trial["baseline"]["misses"] == 4 and trial["baseline"]["hits"] == 3
        assert trial["baseline"]["complete"] == 1
        assert trial["challenger"] == trial["baseline"] | {"capacity": 192}
        exposed = (
            json.dumps(report)
            + repr(e.events())
            + repr(e.cache_trials["demo"].base.entries)
        )
        assert private not in exposed and "sensitive test input" not in exposed
        assert all(k[-1] not in exposed for k in e.query_vectors)
        scope = ct.binding(e, "demo", pin, rev)
        assert ct.begin(e, ("other", "panel", *scope[1:4], "tag"), ["x"], 0) is None
        assert (
            ct.begin(e, ("demo", "panel", "old", *scope[2:4], "tag"), ["y"], 0) is None
        )
        assert change(e, pin, rev, "finish")["trial"]["verdict"] == "INSUFFICIENT"
        assert not change(e, pin, rev, "discard")["trial"]
        calls = encoder.await_count
        assert (await lookup())[0] == original[0] and encoder.await_count == calls


@host
@run
async def test_cancel_during_inference_and_replace(e):
    pin, rev = state(e)
    started, done = asyncio.Event(), asyncio.Event()

    async def encode(items):
        started.set()
        await done.wait()
        return await fake(items)

    change(e, pin, rev)
    old = e.cache_trials["demo"]
    with patch.object(memory, "embed", side_effect=encode):
        task = asyncio.create_task(
            memory.cached_embed(e, "demo", pin, rev, "brakes", [], scope="panel")
        )
        await started.wait()
        with pytest.raises(ValueError):
            change(e, pin, rev, "finish")
        change(e, pin, rev, "discard")
        change(e, pin, rev)
        done.set()
        assert len((await task)[0]) == 1
    assert not old.secret and not old.base.entries
    new = e.cache_trials["demo"]
    assert new.requests == 0
    await e.close()
    assert not new.secret and not e.cache_trials and not e.cache_challenges


@host
@run
async def test_revocation_and_expiry(e):
    pin, rev = state(e)
    change(e, pin, rev)
    old = e.cache_trials["demo"]

    async def revoke(rows):
        e.cfg.allowed_projects["demo"].exclude.append("revoked")
        return await fake(rows)

    with patch.object(memory, "embed", side_effect=revoke):
        await memory.cached_embed(e, "demo", pin, rev, "brakes", [], scope="panel")
    assert not old.secret and not e.cache_trials
    e.cfg.allowed_projects["demo"].exclude.pop()
    change(e, pin, rev)
    trial = e.cache_trials["demo"]
    trial.started -= ct.DURATION + 1
    assert ct.snapshot(e, "demo", pin, rev)["trial"]["verdict"] == "INSUFFICIENT"
    assert not trial.secret and not trial.base.entries
    trial.ended -= ct.RETAIN + 1
    assert not ct.snapshot(e, "demo", pin, rev)["trial"]
    change(e, pin, rev)
    assert not ct.snapshot(e, "demo", pin, "new")["trial"]


@host
@run
async def test_rest_owner_only_and_fences(e):
    _, rev = state(e)
    async with client(e) as c:
        assert (await c.post(CONTROL, json={})).status_code == 401
        await pair(e, c, "read")
        assert (await c.post(CONTROL, json={})).status_code == 403
        token = await pair(e, c, "control")
        assert (await c.post(CONTROL, json={})).status_code == 403
        c.headers["x-csrf"] = token
        status = (await c.post(API, json={})).json()
        assert "cache_experiment" in status
        assert "cache_experiment" not in await semantic.inspect(
            e, "demo", semantic.Inspect(), client=True
        )
        op = command(status["cache_experiment"], rev)
        for override in (
            {"revision": "a" * 40},
            {"candidate": "infinite"},
            {"confirmed": False},
            {"confirmed": 1},
            {"ttl": 300},
            {"generation": "f" * 64},
            {"action": "apply"},
        ):
            assert (await c.post(CONTROL, json=op | override)).status_code == 409
        assert (
            await c.post(CONTROL.replace("demo", "foreign"), json=op)
        ).status_code == 409
        active = await c.post(CONTROL, json=op)
        assert active.is_success and active.json()["trial"]["verdict"] == "RUNNING"
        assert (await c.post(CONTROL, json=op)).status_code == 409
        cancel = command(active.json(), rev, "discard")
        assert (await c.post(CONTROL, json=cancel)).is_success
        assert (await c.post(CONTROL, json=op)).status_code == 409
        assert (await c.post(CONTROL, json=cancel)).status_code == 409
        assert not e.cache_trials


def test_expiration_while_waiting_does_not_evict_out_of_order():
    arm = ct.Arm(2, 10, 0)
    arm.fill(["old"], 0)
    arm.fill(["fresh"], 2)
    assert arm.lookup(["old", "new"], 8) == ("new",)
    arm.fill(["new"], 11)
    assert arm.evictions == 1
    assert arm.lookup(["fresh", "old", "new"], 11) == ("fresh", "old")
    assert arm.view(12)["entry_seconds"] == 20


@host
@run
async def test_late_fill_and_lookup(e):
    pin, rev = state(e)
    change(e, pin, rev)
    t = e.cache_trials["demo"]
    request = t.begin(["x"], 0, t.started)
    deadline = t.started + ct.DURATION
    assert t.begin(["y"], 0, deadline) is None
    with patch.object(
        ct.atlas,
        "check_policy",
        side_effect=lambda _: setattr(t, "started", t.started - ct.DURATION - 1),
    ):
        ct.settle(e, (t, request), False)
    assert t.ended and t.pending == 1 and not t.base.entries
    assert t.view(deadline)["verdict"] == "INCOMPLETE" and t.base.peak == 0


@host
@run
async def test_database_failure_does_not_enable_measurement(e):
    import sqlite3

    pin, rev = state(e)
    with (
        patch.object(e, "emit", side_effect=sqlite3.OperationalError("locked")),
        pytest.raises(sqlite3.OperationalError),
    ):
        change(e, pin, rev)
    assert not e.cache_trials
    change(e, pin, rev)
    with (
        patch.object(e, "emit", side_effect=sqlite3.OperationalError("locked")),
        pytest.raises(sqlite3.OperationalError),
    ):
        change(e, pin, rev, "finish")
    assert not e.cache_trials["demo"].ended
    change(e, pin, rev, "discard")


@host
@run
async def test_replay_request_fails_after_revocation(e):
    pin, rev = state(e)
    op = command(ct.snapshot(e, "demo", pin, rev), rev)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        validate = ct.atlas.validate

        async def disable(*args, **kwargs):
            await validate(*args, **kwargs)
            e.cfg.agent_rag = False

        with patch.object(ct.atlas, "validate", side_effect=disable):
            assert (await c.post(CONTROL, json=op)).status_code == 409
        assert not e.cache_trials


def test_replay_matches_live_cache_on_overlapping_batches():
    """Compare against get/prune/put rather than a second expected-value formula."""
    from random import Random
    from types import SimpleNamespace

    from worker import semantic_cache

    rng = Random(1701)
    now = 0
    arm = ct.Arm(11, semantic_cache.TTL, now)
    real = {}
    work = []
    with patch.object(semantic_cache, "time", SimpleNamespace(monotonic=lambda: now)):
        for _ in range(500):
            now += rng.randint(0, 35)
            if work and (len(work) > 5 or rng.random() < 0.45):
                missing = work.pop(rng.randrange(len(work)))
                for key in missing:
                    semantic_cache.put(real, key, b"value", bound=11)
                arm.fill(missing, now)
            else:
                keys = [rng.randrange(17) for _ in range(rng.randint(1, 9))]
                semantic_cache.prune(real)
                absent = tuple(
                    dict.fromkeys(
                        k for k in keys if semantic_cache.get(real, k) is None
                    )
                )
                assert arm.lookup(keys, now) == absent
                work.append(absent)
            assert list(arm.entries.items()) == [(k, row[0]) for k, row in real.items()]


@host
@run
async def test_limits_and_incomplete_inference(e):
    pin, rev = state(e)
    change(e, pin, rev)
    active = e.cache_trials["demo"]
    with (
        patch.object(memory, "embed", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        await memory.cached_embed(e, "demo", pin, rev, "search", [], scope="panel")
    assert not active.base.entries and not active.other.entries and active.failed == 1
    assert change(e, pin, rev, "finish")["trial"]["verdict"] == "INCOMPLETE"
    change(e, pin, rev, "discard")
    with patch.object(ct, "MAX_TRIALS", 0), pytest.raises(ValueError):
        change(e, pin, rev)
    assert not e.cache_trials
    change(e, pin, rev)
    with patch.object(ct, "LIMIT", 1), patch.object(memory, "embed", side_effect=fake):
        await memory.cached_embed(e, "demo", pin, rev, "search", [], scope="panel")
    assert not e.cache_trials["demo"].secret
    assert ct.snapshot(e, "demo", pin, rev)["trial"]["verdict"] == "INSUFFICIENT"
