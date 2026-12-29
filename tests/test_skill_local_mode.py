"""Disposable catalogs and controlled encoders only. No live model or provider."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from worker import (
    lab_backup,
    lab_workloads,
    local_order,
    memory,
    order_fallback,
    runtime,
)
from worker import skill_duplicates as dup
from worker import skill_library as library
from worker import skill_pair_metrics as metrics
from worker.center import ORIGIN, app_for
from worker.engine import Engine

from .test_profiles import put
from .test_skill_library import encoder, pair, scan, skill
from .test_skill_pair_metrics import cohort, sample
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def switch(e, target):
    return dup.set_mode(e, target, dup.status(e)["generation"])


def test_old_settings_fail_closed_and_changes_require_current_generation(e):
    assert dup.status(e)["mode"] == "OFF"
    e.providers.save(dup.STATE, enabled=True, generation=4, next_at=123)
    assert dup.status(e)["mode"] == "CODEX"
    local = switch(e, "LOCAL")
    assert not local["enabled"] and local["generation"] == 5
    assert e.providers.read(dup.STATE)["enabled"] is False
    assert switch(e, "LOCAL") == local
    with pytest.raises(ValueError):
        dup.set_mode(e, "CODEX", 4)
    with pytest.raises(ValueError):
        dup.configure(e, True)
    assert dup.status(e) == local
    assert switch(e, "CODEX")["next_at"] == 123
    assert dup.mode({"local_scan": True, "enabled": True}) == "OFF"
    assert dup.mode({"enabled": 1}) == "OFF"
    assert dup.mode({"enabled": True, "local_scan": "false"}) == "OFF"


@run
async def test_local_metrics_without_cloud_or_review_history_selection(e):
    files = cohort(e)
    e.cfg.codex_supervision = True
    switch(e, "LOCAL")
    e.providers.adapters.clear()
    statements = []
    e.db.set_trace_callback(statements.append)
    try:
        with (
            patch.object(e.providers, "quota", side_effect=AssertionError),
            patch.object(dup, "cloud_ok", side_effect=AssertionError),
            patch.object(dup, "schedule", side_effect=AssertionError),
            patch.object(e, "submit", side_effect=AssertionError),
        ):
            calls = await scan(e)
            assert calls.await_count == 2
            snap = metrics.current(e)
            assert snap and snap.queue_ms >= 0
            status = dup.status(e)
            assert status["mode"] == "LOCAL" and status["method"] == "NPU"
            assert status["elapsed_ms"] >= snap.queue_ms
            assert (await metrics.evaluate(e, sample(files), status["checked_at"]))[
                "cases"
            ] == 2
            assert not (await scan(e)).called
    finally:
        e.db.set_trace_callback(None)
    assert not any("skill-pair/" in sql for sql in statements)
    assert not e.all() and not e.providers.read(dup.STATE).get("last_review")
    assert len(dup.visible(e, None)) == 3
    assert "PRIVATE_BODY" not in str(e.providers.read(dup.STATE))


@run
async def test_local_selection_ignores_cloud_and_spent_ranking(e):
    pair(e, cross=False)
    names = [f"skill-{n}" for n in range(8)]
    for name in names:
        skill(e, "demo", name)
    put(e, version=1, text="[skills]\nshared=" + str(names))
    v, _, index = library.load(e, "demo")
    a, b = [dup.ref(e, "demo", v, n, index.entries[n]) for n in names[:2]]
    e.providers.save(dup.versions({"a": a, "b": b}), spent=True)
    switch(e, "LOCAL")
    await scan(e)
    candidates = e.providers.read(dup.STATE)["pairs"]
    assert len(candidates) == dup.MAX_PAIRS
    assert (candidates[0]["a"], candidates[0]["b"]) == (a, b)
    assert not dup.schedule(e, candidates)
    assert not e.all()


@run
async def test_local_restart_then_cloud_never_reuses_old_shortlist(e):
    c, k, _, _ = pair(e)
    switch(e, "LOCAL")
    await scan(e)
    before = dup.status(e)
    candidates = e.providers.read(dup.STATE)["pairs"]
    sig = dup.signature(candidates[0])
    assert not dup.allowed(e, "demo", sig)
    again = Engine(e.cfg, e.cwd)
    try:
        again.daemon = True
        assert dup.status(again) == before
        assert not metrics.current(again)
        assert not (await scan(again)).called
        assert dup.visible(again, None)
    finally:
        again.db.close()
    assert switch(e, "CODEX")["next_at"] == before["next_at"]
    assert not dup.allowed(e, "demo", sig)
    assert not dup.schedule(e, candidates)
    assert not (await scan(e)).called
    assert not c.calls and not k.calls and not e.all()
    e.providers.save(dup.STATE, next_at=0)
    await scan(e)
    assert len(c.calls) == 1


@run
async def test_revocation_during_encoder_prevents_both_schedule_and_evidence(e):
    c, k, _, _ = pair(e)

    async def revoke(rows):
        switch(e, "LOCAL")
        return await encoder(rows)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=revoke),
    ):
        await dup.cycle(e)
    assert not metrics.current(e) and not dup.visible(e, None)
    assert not c.calls and not k.calls and not e.all()
    assert dup.status(e)["state"] == "WAITING" and dup.status(e)["mode"] == "LOCAL"
    assert not (await scan(e)).called


@run
async def test_revoke_after_reservation_cannot_replay_or_refund(e):
    c, k, _, _ = pair(e)
    with patch.object(e, "start"):
        await scan(e)
    task = e.all()[0]
    state = e.providers.read(dup.STATE)
    assert dup.allowed(e, task["project"], task["order_digest"])
    mark = dup.versions(state["pairs"][0])
    for target in ("LOCAL", "OFF", "CODEX"):
        switch(e, target)
        assert not dup.allowed(e, task["project"], task["order_digest"])
        with pytest.raises(ValueError):
            order_fallback.prompt(e, task)
        after = e.providers.read(dup.STATE)
        assert all(
            state[field] == after[field]
            for field in ("last_review", "next_at", "history")
        )
        assert e.providers.read(mark)["task"] == task["task_id"]
        assert not (await scan(e)).called
    assert not c.calls and not k.calls


@run
async def test_revoked_after_prompt_before_carrier_stdin(e):
    checks = []

    async def invoke(cfg, folder, prompt, sid, execute):
        process = Mock(returncode=0)
        process.stdout.read = AsyncMock(return_value=b"")
        process.stderr.read = AsyncMock(return_value=b"")
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock(return_value=0)

        async def launch(*args, **kwargs):
            if args[0] == "/usr/bin/systemd-run":
                switch(e, "LOCAL")
            return process

        with (
            patch.object(asyncio, "create_subprocess_exec", side_effect=launch),
            patch.object(lab_workloads, "inactive", return_value=True),
            pytest.raises(ValueError, match="review disabled"),
        ):
            await runtime.run(
                cfg, ["fixture"], prompt.encode(), 4096, 2, codex_events=True
            )
        checks.append((process.stdin.write.call_count, process.stdin.close.call_count))
        return None, {"verdict": "SHARE_CANDIDATE", "reason": "SAME_PURPOSE"}, 0

    pair(e, invoke)
    await scan(e)
    assert checks == [(0, 1)]
    assert "skill_verdict" not in e.all()[0]
    assert dup.status(e)["mode"] == "LOCAL"


@run
async def test_restore_clears_local_mode_without_refunding_clock(e):
    pair(e)
    switch(e, "LOCAL")
    await scan(e)
    before = dup.status(e)
    other = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "other")}), e.cwd
    )
    try:
        e.db.backup(other.db)
        lab_backup.restrict_restored(e, other)
        assert dup.status(other)["mode"] == "OFF"
        assert not dup.visible(other, None)
        assert switch(other, "LOCAL")["next_at"] == before["next_at"]
    finally:
        other.db.close()


@run
async def test_global_control_only_and_scoped_refresh(e):
    pair(e)
    url = "/api/skill-library"
    body = {
        "action": "configure",
        "mode": "LOCAL",
        "generation": dup.status(e)["generation"],
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        for role in ("read", "control"):
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            assert (await c.post(url, json=body)).status_code == 403
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                "csrf"
            ] or "invalid"
            reply = await c.post(url, json=body)
            if role == "read":
                assert reply.status_code == 403
                assert (await c.post(url, json={"action": "review"})).status_code == 403
        assert reply.status_code == 200 and reply.json()["mode"] == "LOCAL"
        assert not reply.json()["enabled"]
        for change in (
            {"mode": "CODEX"},
            {"enabled": True},
            {"project": "demo"},
            {"generation": None},
            {"action": "list"},
        ):
            assert (await c.post(url, json=body | change)).status_code == 409
        assert (
            await c.post(url, json={"action": "configure", "enabled": True})
        ).status_code == 409
        assert (await c.post(url, json=body | {"mode": "AUTO"})).status_code == 422
        await scan(e)
        with patch.object(library, "project", side_effect=AssertionError):
            global_data = (await c.post(url, json={"action": "review"})).json()
            scoped = (
                await c.post(url, json={"action": "review", "project": "demo"})
            ).json()
        assert global_data["pairs"] and global_data["prefilter"]
        assert "projects" not in global_data
        assert (
            not scoped["pairs"]
            and not scoped["prefilter"]
            and "beta" not in str(scoped)
        )
        assert (
            await c.post(url, json={"action": "review", "project": None})
        ).status_code == 409


@run
async def test_sse_delayed_review_invalidates_without_sending_verdict(e):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed(*args):
        entered.set()
        await release.wait()
        return None, {"verdict": "KEEP_SEPARATE", "reason": "DIFFERENT_CONSTRAINTS"}, 0

    pair(e, delayed)
    work = asyncio.create_task(scan(e))
    try:
        await asyncio.wait_for(entered.wait(), 8)
        row = library.review_page(e)["pairs"][0]
        assert row["status"] == "RUNNING" and "verdict" not in row
        last = e.events(latest=True)[0]["event_id"]
    finally:
        release.set()
        await work
    changes = [
        x
        for x in e.events(last)
        if x["sanitized_payload"].get("refresh") == "skill_scan"
    ]
    assert [x["event_type"] for x in changes] == ["TASK_COMPLETED"]
    assert "KEEP_SEPARATE" not in str(changes) and "Review expected" not in str(changes)
    assert library.review_page(e)["pairs"][0]["verdict"] == "KEEP_SEPARATE"


def test_bounded_selection_matches_full_materialization_mixed_scopes():
    import math
    import random

    from .skill_scan_bench import reference

    rng = random.Random(190)
    for n in (0, 1, 6, 16, 19, 32, 64):
        for trial in range(10):
            # Repeated digests can reappear through better authorized copies.
            rows = []
            for i in range(n):
                digest = rng.randrange(1, n + 1)
                scope = rng.choice(("shared", "codex", "kimi"))
                record = [f"p{i % 5}", f"x{i:03}", f"{digest:064x}", scope, "pin"]
                angle = (digest % 7) * 0.13
                vector = None if trial == 0 else [math.sin(angle), math.cos(angle)]
                rows.append((record, vector))
            eligible = {tuple(r) for r, _ in rows if trial % 3 and rng.randrange(2)}
            reviewed = {
                dup.versions({"a": a, "b": b})
                for (a, _), (b, _) in zip(rows[1:], rows, strict=False)
                if trial % 2 and rng.randrange(2)
            }

            def run_method(
                method, rows=rows, n=n, reviewed=reviewed, eligible=eligible
            ):
                evidence = metrics.Evidence(
                    0, 0, [r for r, _ in rows], n, dup.MIN_SCORE
                )
                selected = method(rows, reviewed, eligible, evidence)
                return selected, evidence.passed, evidence.shortlist

            assert run_method(dup.compare) == run_method(reference)
