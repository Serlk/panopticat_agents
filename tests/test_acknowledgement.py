"""Operator feedback is separate from the independent integration gate."""

from unittest.mock import patch

import httpx
import pytest

from worker import trees
from worker.center import ORIGIN, app_for, view
from worker.store import move

from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


async def pending(e, partial):
    e.register(e.cwd, "demo")
    with patch.object(e, "start"):
        i = e.submit(job())["task_id"]
    t = e.task(i)
    base, _ = await e.prepare(t)
    move(t, "RUNNING")
    t["owner"] = "codex"
    if partial:
        t["omitted"] = {"unavailable.txt": "link"}
    e.checkpoint(t, {**base, "output.md": trees.encode(b"result")})
    move(t, "COMPLETED")
    move(t, "REVIEW_PENDING")
    e.save(t)
    return i, {
        "project": "demo",
        "expected_revision": t["result_revision"],
        "expected_updated": t["updated"],
        "proposal_only": partial,
    }


@run
async def test_proposal_review(e):
    i, body = await pending(e, True)
    revision = body["expected_revision"]
    url = f"/api/review/{i}/acknowledge"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e, None)),
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
    ) as c:
        assert (await c.post(url, json=body)).status_code == 401
        for role in ("read", "control"):
            c.cookies.clear()
            c.headers.pop("x-csrf", None)
            code = (await c.post("/api/session", json={})).json()["code"]
            e.pair({"code": code, "role": role})
            assert (await c.post(url, json=body)).status_code == 403
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                "csrf"
            ] or "unavailable"
            if role == "read":
                assert (await c.post(url, json=body)).status_code == 403
        assert (await c.post(url, json=body | {"reviewer": "human"})).status_code in (
            400,
            422,
        )
        for override in (
            {"expected_revision": "f" * 64},
            {"project": "other"},
            {"expected_updated": 1.0},
            {"proposal_only": False},
        ):
            assert (await c.post(url, json=body | override)).status_code == 409
        missing = "f" * 32
        assert (await c.post(url.replace(i, missing), json=body)).status_code == 409
        assert not (e.root / ("lock-" + missing)).exists()
        with e.lock(i):
            assert (await c.post(url, json=body)).status_code == 409
        with patch.object(e.providers, "stopped", return_value=False):
            assert (await c.post(url, json=body)).status_code == 409
        assert e.task(i)["status"] == "REVIEW_PENDING"
        assert (await c.post(url, json=body)).status_code == 200
        assert (await c.post(url, json=body)).status_code == 409
        files = (await c.get(f"/api/review/{i}")).json()["files"]
        assert files["created"] == ["output.md"]
    t = e.task(i)
    assert t["status"] == "PROPOSAL_ACCEPTED"
    assert view(t)["operator_ack"] == revision
    assert not any(
        t.get(x)
        for x in ("approval", "confirmed", "reviewed", "tested", "decision", "cursor")
    )
    assert not (e.cwd / "output.md").exists()
    with pytest.raises(ValueError):
        e.apply(i, revision)
    with pytest.raises(ValueError):
        e.feedback(i, "reopen", resume=True)
    records = [x for x in e.events() if x["event_type"] == "PROPOSAL_ACCEPTED"]
    assert len(records) == 1 and records[0]["agent_id"] == "operator"
    assert records[0]["sanitized_payload"]["revision"] == revision
    assert not any(x["event_type"] == "REVIEW_APPROVED" for x in e.events())


@run
async def test_no_objections_does_not_authorize_integration(e):
    i, body = await pending(e, False)
    revision = body["expected_revision"]

    def ack(proposal=False):
        e.acknowledge(i, "demo", revision, e.task(i)["updated"], proposal_only=proposal)

    with pytest.raises(ValueError):
        ack(True)
    ack()
    t = e.task(i)
    assert t["operator_ack"] == revision and t["status"] == "REVIEW_PENDING"
    assert not t.get("approval") and not t.get("reviewed")
    with pytest.raises(ValueError):
        ack()
    with pytest.raises(ValueError):
        e.apply(i, revision)
    with pytest.raises(ValueError):
        e.approve(i, revision, "Independent review")
    with patch.object(e, "start"):
        e.feedback(i, "please revise")
    assert not e.task(i).get("operator_ack")


@run
async def test_digest_mismatch_and_plan_block_ack(e):
    i, body = await pending(e, True)
    rev = body["expected_revision"]
    t = e.task(i)
    for k, v in (("phase", "plan"), ("advisory", True)):
        e.save({**t, k: v})
        with pytest.raises(ValueError):
            e.acknowledge(i, "demo", rev, e.task(i)["updated"], proposal_only=True)
    e.save(t)
    (e.folder(i) / (rev + ".json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        e.acknowledge(i, "demo", rev, t["updated"], proposal_only=True)
    assert not e.task(i).get("operator_ack")


@run
async def test_proposal_without_test_policy_and_dependencies(e):
    i, body = await pending(e, False)
    with patch.object(e, "start"):
        dependent = e.submit(job(depends_on=[i]))["task_id"]
        waiting = e.submit(job(depends_on=[i]))["task_id"]
        e.providers.waiting(e.task(waiting), "quota")
    e.cfg.allowed_projects["demo"].test.clear()
    e.acknowledge(
        i,
        "demo",
        body["expected_revision"],
        body["expected_updated"],
        proposal_only=True,
    )
    assert e.task(i)["status"] == "PROPOSAL_ACCEPTED"
    with (
        patch.object(e.providers, "choose", return_value=(None, "quota")) as choose,
        patch.object(e, "execute") as execute,
    ):
        e.providers.tick()
        await e.schedule(dependent)
        choose.assert_not_called()
        assert e.task(waiting)["reason"] == "dependency"
        execute.assert_not_called()
    child = e.task(dependent)
    assert child["status"] == "FAILED" and child["reason"] == "dependency"
    with patch.object(e, "start"):
        assert not e.submit(job())["depends_on"]
