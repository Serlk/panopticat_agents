"""Private temporary Git repositories, fake diagnostics and guarded adapter only."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest
from worker import p100, profiles, provider_api, strata_access, trees
from worker import p100_auto as auto
from worker.engine import Engine

from .test_system import e as e  # noqa: PLC0414
from .test_system import run
from .test_task_outputs import check, edit

OK = {
    "status": "ok",
    "label": "error",
    "indices": [2],
    "temperature": 54,
    "prompt_eval_count": 64,
    "eval_count": 9,
}
TEXT = "fixture private line\nTraceback local-private-address\ncustom text\nTypeError: hidden-value\nFAILED"


def allow(e):
    e.register(e.cwd, "demo")
    e.providers.adapters["p100"] = p100.P100()
    e.providers.save("provider/p100", enabled=True)
    assert strata_access.enroll(e, "p100")["granted"] == 1
    e.daemon = True
    with patch.object(p100, "installed", return_value=True):
        auto.configure(e, True)


def event(e):
    return next(x for x in e.events(latest=True) if x["event_type"] == "TEST_COMPLETED")


@run
async def test_bulk_pinned_readonly(e):
    e.register(e.cwd, "demo")
    e.cfg.strata.enabled = True
    grant = e.cfg.allowed_projects["demo"]
    grant.providers = ["codex"]
    grant.strata_readonly = True
    assert not p100.allowed(e, "demo")
    for provider in ("p100", "strata"):
        assert strata_access.enroll(e, provider)["granted"] == 1
        assert strata_access.enroll(e, provider)["granted"] == 1
    assert e.providers.strata_allowed("demo") and p100.allowed(e, "demo")
    assert grant.providers == ["codex"]
    assert not e.providers.data_allowed({"project": "demo"}, "p100")
    assert (
        "p100"
        in profiles.effective(e, profiles.stored(e, "demo")[1])["values"][
            "allowed_providers"
        ]
    )
    e.providers.save("provider/p100", enabled=True)
    req = p100.Brief(action="extract", question="why?", lines=["line1", "line2"])
    sent = AsyncMock(return_value=OK)
    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", sent),
    ):
        assert (await p100.consult(e, req))["indices"] == [2]
        e.providers.save("p100-root/demo", revoked=True)
        assert not strata_access.enroll(e, "p100")["granted"]
        with pytest.raises(ValueError):
            await p100.consult(e, req)
        assert sent.await_count == 1 and e.providers.strata_allowed("demo")


def test_pin_and_project_boundary(e):
    allow(e)
    e.providers.save("p100-root/demo", pin="stale")
    assert (
        not p100.allowed(e, "demo") and not strata_access.enroll(e, "p100")["granted"]
    )
    other = e.cwd.parent / "nested"
    other.mkdir()
    trees.git(other, "init", "-b", "main")
    pid = e.register(other, watch=True)
    assert not p100.allowed(e, pid)
    assert strata_access.enroll(e, "p100")["granted"] == 1
    assert p100.allowed(e, pid, automatic=True)
    assert not e.providers.strata_allowed(pid)
    e.db.execute("UPDATE registry SET archived=1 WHERE id=?", (pid,))
    assert not p100.allowed(e, pid, automatic=True)


@run
async def test_triage_guard_scope_and_restart(e):
    i = await edit(e)
    allow(e)
    await check(e, i, TEXT, 1)
    original = e.task(i)
    sent = AsyncMock(return_value=OK)
    ev = event(e)
    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", sent),
    ):
        await auto.triage(e, ev, live_config=False)
        assert sent.await_count == 1
        assert json.loads(sent.await_args.args[0])["lines"] == [
            "Line 2: Traceback",
            "Line 4: TypeError",
            "Line 5: failed",
        ]
        assert e.task(i) == original and e.task(i)["status"] == "REVIEW_PENDING"
        result = e.report(e.task(i))["untrusted_p100_diagnostic"]
        assert result["lines"] == [4] and result["verified"] is False
        assert "hidden-value" not in json.dumps(e.events())
        e2 = Engine(e.cfg, e.cwd)
        e2.daemon = True
        e2.providers.save(auto.SETTING, until=0)
        await auto.triage(e2, ev, live_config=False)
        assert sent.await_count == 1
        assert e2.report(e2.task(i))["untrusted_p100_diagnostic"] == result
        await check(e, i, TEXT, 1)
        assert not auto.hint(e, e.task(i))
        await auto.triage(e, event(e), live_config=False)
        assert sent.await_count == 2
        assert auto.hint(e, e.task(i))["output_event"] == event(e)["event_id"]
        await check(e, i, "ok", 0)
        assert "untrusted_p100_diagnostic" not in e.report(e.task(i))
        await auto.triage(e, ev, live_config=False)
        assert sent.await_count == 2


@run
async def test_disabled_paused_and_revoked(e):
    i = await edit(e)
    allow(e)
    await check(e, i, TEXT, 1)
    ev = event(e)

    async def revoke(body, validate):
        auto.configure(e, False)
        validate()
        raise AssertionError

    with (
        patch.object(p100, "exchange", side_effect=revoke) as sent,
        patch.object(p100, "installed", return_value=False) as bridge,
    ):
        await auto.triage(e, ev, live_config=False)
        bridge.return_value = True
        e.providers.save("provider/p100", paused=True)
        with pytest.raises(ValueError):
            await auto.triage(e, ev, live_config=False)
        e.providers.save("provider/p100", paused=False)
        sent.assert_not_awaited()
        await auto.triage(e, ev, live_config=False)
        assert not auto.hint(e, e.task(i))
        await auto.triage(e, ev, live_config=False)
        auto.configure(e, True)
        await auto.triage(e, ev, live_config=False)
        assert sent.await_count == 1


@run
async def test_daemon_event_without_client(e):
    i = await edit(e)
    allow(e)
    sent = AsyncMock(return_value=OK)
    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", sent),
        patch("worker.policy.load", return_value=e.cfg),
    ):
        task = asyncio.create_task(auto.monitor(e))
        await asyncio.sleep(0)
        try:
            await check(e, i, TEXT, 1)
            async with asyncio.timeout(3):
                while not auto.hint(e, e.task(i)):
                    await asyncio.sleep(0.01)
            assert sent.await_count == 1 and e.task(i)["tested"] is None
            row = next(
                p for p in provider_api.snapshot(e)["providers"] if p["id"] == "p100"
            )
            assert row["auto_diagnostics"]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def test_limited_vocabulary():
    assert auto.signals("password=fixture\nfilename /private") == []
    assert auto.signals("warning raw\n" * 35) == [(i, "warning") for i in range(1, 25)]


def test_revalidation_is_manual_bound_and_revocable(e):
    from worker.admin import identity

    allow(e)
    g = e.cfg.allowed_projects["demo"]
    e.providers.save("p100-root/demo", pin="stale")
    assert not strata_access.enroll(e, "p100", revalidate=True)["granted"]
    g.identity = identity(g.root)
    assert (
        strata_access.enroll(e, "p100", revalidate=True, preview=True)["revalidated"]
        == 1
    )
    assert not p100.pinned(e, "demo")
    assert not strata_access.enroll(e, "p100")["granted"]
    assert strata_access.enroll(e, "p100", revalidate=True)["granted"] == 1
    assert p100.pinned(e, "demo")
    e.providers.save("p100-root/demo", revoked=True)
    assert not strata_access.enroll(e, "p100", revalidate=True)["granted"]
    assert not p100.pinned(e, "demo")


def test_cloud_evidence_and_no_cloud_grant(e):
    from worker import cloud

    e.cfg.allowed_projects.clear()
    e.cfg.registered_cloud_providers = ["codex"]
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        pid = e.register(e.cwd, watch=True)
        saved = e.providers.read("cloud-root/" + pid)
        assert saved
        e.providers.save("strata-root/" + pid, pin="old")
        assert not strata_access.enroll(e, "p100")["granted"]
        e.providers.save("cloud-root/" + pid, root_id="mismatch")
        assert not strata_access.enroll(e, "p100", revalidate=True)["granted"]
        e.providers.save("cloud-root/" + pid, **saved)
        assert strata_access.enroll(e, "p100", revalidate=True)["granted"] == 1
        assert e.providers.read("cloud-root/" + pid) == saved
        assert cloud.policy(e, pid).providers == ["codex"]


def test_revoke_keeps_remaining_profile_and_denial(e):
    allow(e)
    grant = e.cfg.allowed_projects["demo"]
    grant.providers = ["codex"]
    e.cfg.strata.enabled = True
    assert not strata_access.enroll(e)["granted"]
    grant.strata_readonly = True
    assert strata_access.enroll(e)["granted"] == 1
    p = profiles.stored(e, "demo")[1]
    p.allowed_providers = ["codex", "strata", "p100"]
    for key in ("p100", "strata"):
        e.providers.save(key + "-root/demo", revoked=True)
    assert profiles.effective(e, p)["values"]["allowed_providers"] == ["codex"]


def test_linked_source_inherits_parent_exclusions(e):
    grant = e.cfg.allowed_projects["demo"]
    grant.strata_readonly = True
    grant.exclude = ["internal/*"]
    e.cfg.strata.enabled = True
    e.register(e.cwd, "demo")
    wt = e.cwd.parent / "linked"
    trees.git(e.cwd, "worktree", "add", "--detach", str(wt), "HEAD")
    pid = e.register(wt, watch=True)
    assert strata_access.enroll(e)["granted"] == 2
    assert "internal/*" in strata_access.access(e, pid).exclude
    e.providers.save("strata-root/demo", revoked=True)
    with pytest.raises(ValueError):
        strata_access.access(e, pid)


@run
async def test_backpressure_and_snapshot_mismatch(e):
    from worker import lab_capacity

    i = await edit(e)
    allow(e)
    await check(e, i, TEXT, 1)
    ev = event(e)
    sent = AsyncMock(return_value=OK)
    with (
        patch.object(p100, "installed", return_value=True),
        patch.object(p100, "exchange", sent),
    ):
        lab_capacity.configure(e, "GAMING", False)
        await auto.triage(e, ev, live_config=False)
        lab_capacity.configure(e, "DEVELOPMENT", False)
        t = e.task(i)
        t["result_revision"] = "0" * 64
        e.save(t)
        await auto.triage(e, ev, live_config=False)
        sent.assert_not_awaited()
        assert not auto.hint(e, t)
