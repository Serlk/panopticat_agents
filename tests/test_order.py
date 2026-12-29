import json
import uuid
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from worker import board, center, order, strata, workload_cost

from .test_strata import grant
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def add(e, title="Test   card"):
    e.register(e.cwd, "demo")
    a = center.Action(
        action="card_create", id="demo", card=board.Card(title=title, status="READY")
    )
    x = board.prepare(e, a)
    board.persist(e, x)
    return x["task_id"]


def request(d, action="accept", decision_id=None):
    return order.Decision(
        project="demo",
        digest=d,
        action=action,
        request_id=uuid.uuid4().hex,
        decision_id=decision_id,
    )


def sample(e, kind="title"):
    return next(x for x in order.report(e, "demo")["items"] if x["kind"] == kind)


def test_undo_and_concurrent_dispatch(e):
    i = add(e)
    x = sample(e)
    d = request(x["digest"])
    assert board.lookup(e, i)["version"] == 1
    assert order.decide(e, d) == order.decide(e, d)
    assert board.lookup(e, i)["title"] == "Test card"
    undo = request(d.digest, "undo", d.request_id)
    assert order.decide(e, undo) == order.decide(e, undo)
    after = board.lookup(e, i)
    assert after["version"] == 3 and after["title"] == "Test   card"
    assert len(order.report(e, "demo")["history"]) == 2 and not e.all()
    new = request(sample(e)["digest"])
    e.db.execute("UPDATE cards SET job_id='newjob' WHERE id=?", (i,))
    with pytest.raises(ValueError):
        order.decide(e, new)


def test_annotation_only(e):
    add(e, "Task")
    add(e, "task")
    d = request(sample(e, "duplicate")["digest"])
    before = list(e.db.execute("SELECT * FROM cards"))
    order.decide(e, d)
    assert sample(e, "duplicate")["marked"]
    assert before == list(e.db.execute("SELECT * FROM cards"))
    order.decide(e, request(d.digest, "undo", d.request_id))
    assert not sample(e, "duplicate")["marked"]
    order.decide(e, request(d.digest))
    with pytest.raises(ValueError):
        order.decide(e, request(d.digest, "undo", d.request_id))
    assert sample(e, "duplicate")["marked"]


def test_no_overwrite_or_cross_project(e):
    i = add(e)
    d = request(sample(e)["digest"])
    other = e.root / "other"
    other.mkdir()
    pid = e.register(other, watch=True)
    with pytest.raises(ValueError):
        order.decide(e, d.model_copy(update={"project": pid}))
    order.decide(e, d)
    x = board.lookup(e, i)
    board.save(e, x | {"title": "Another edit"})
    with pytest.raises(ValueError):
        order.decide(e, request(d.digest, "undo", d.request_id))
    assert board.lookup(e, i)["title"] == "Another edit"
    assert not order.report(e, "demo")["history"][0]["can_undo"]


@run
async def test_auth_and_review(e):
    add(e)
    app = center.app_for(e)
    async with httpx.AsyncClient(
        base_url=center.ORIGIN,
        headers={"Origin": center.ORIGIN},
        transport=httpx.ASGITransport(app=app),
    ) as c:
        for role in ["read", "control"]:
            c.cookies.clear()
            code = (await c.post("/api/session", json={})).json()["code"]
            e.pair({"code": code, "role": role})
            data = (await c.get("/api/order/demo")).json()
            body = request(data["items"][0]["digest"]).model_dump()
            assert (await c.post("/api/order", json=body)).status_code == 403
        c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()["csrf"]
        for extra in [
            {"action": "close"},
            {"title": "injected"},
            {"action": "dispatch"},
        ]:
            assert (await c.post("/api/order", json=body | extra)).status_code == 422
        assert (await c.post("/api/order", json=body)).status_code == 200
        assert (
            await c.post("/api/order", json=body | {"request_id": "b" * 32})
        ).status_code == 409


def answer(payload):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(payload)},
            }
        ]
    }


@run
async def test_metadata_only(e):
    add(e, "PrivateTitle   sensitive")
    d = request(order.report(e, "demo")["signature"], "triage")
    with pytest.raises(ValueError):
        order.decide(e, d)
    a = grant(e)
    a.client = AsyncMock()
    a.client.inspect.return_value = {"state": "idle", "queued": 0}
    a.client.request.return_value = answer({"ranking": [1, 0]})
    with (
        patch("worker.strata_access.index", side_effect=AssertionError),
        patch("worker.runtime.offline", side_effect=AssertionError),
    ):
        i = order.decide(e, d)["task"]
        assert order.decide(e, d)["task"] == i
        await e.live[i]
    t = e.task(i)
    assert workload_cost.source(t) == "TRIAGE"
    assert t["status"] == "COMPLETED" and t["local_only"]
    a.client.request.assert_awaited_once()
    body = a.client.request.await_args.args[1]
    assert (
        "tools" not in body
        and "PrivateTitle" not in str(body)
        and "demo" not in str(body)
    )
    assert set(json.loads(body["messages"][1]["content"])[0]) == {
        "index",
        "flag",
        "stage",
        "age_days",
    }
    data = order.report(e, "demo")
    assert data["advice"]["recommendations"] == [
        data["items"][j]["digest"] for j in [1, 0]
    ]
    assert not data["history"]
    add(e, "Changed")
    assert not order.report(e, "demo")["advice"]


@run
async def test_untrusted_output(e):
    client = AsyncMock()
    for payload in [
        {"ranking": [1]},
        {"ranking": [0, 0]},
        {"ranking": [True]},
        {"ranking": [0], "action": "delete"},
    ]:
        client.request.return_value = answer(payload)
        with pytest.raises(strata.Failure):
            await strata.rank(client, "[{}]", lambda: None)


@run
async def test_bad_reply_can_be_retried_and_receipt_replayed(e):
    add(e)
    a = grant(e)
    a.client = AsyncMock()
    a.client.inspect.return_value = {"state": "idle", "queued": 0}
    a.client.request.side_effect = [
        answer({"ranking": [100]}),
        answer({"ranking": [0]}),
    ]
    d = request(order.report(e, "demo")["signature"], "triage")
    i = order.decide(e, d)["task"]
    await e.live[i]
    assert e.task(i)["status"] == "FAILED"
    j = order.decide(e, request(d.digest, "triage"))["task"]
    assert i != j
    await e.live[j]
    assert e.task(j)["status"] == "COMPLETED"
    add(e, "Another card")
    assert order.decide(e, d)["task"] == i
    assert a.client.request.await_count == 2


@run
async def test_stale_turn_only_ranking_is_readonly(e):
    e.register(e.cwd, "demo")
    x = board.observe(e, "demo", "private-session", "turn", "TURN_STARTED", "")
    board.save(e, x | {"updated": 1})
    data = order.report(e, "demo")
    assert len(data["items"]) == 1
    item = data["items"][0]
    assert item["kind"] == "stale" and item["execution"]
    with pytest.raises(ValueError):
        order.decide(e, request(item["digest"]))
    a = grant(e)
    a.client = AsyncMock()
    a.client.inspect.return_value = {"state": "idle", "queued": 0}
    a.client.request.return_value = answer({"ranking": [0]})
    i = order.decide(e, request(data["signature"], "triage"))["task"]
    await e.live[i]
    payload = str(a.client.request.await_args.args)
    assert "private-session" not in payload and x["task_id"] not in payload
    assert order.report(e, "demo")["advice"]["recommendations"] == [item["digest"]]
    assert board.lookup(e, x["task_id"])["status"] == "RUNNING"
    board.observe(e, "demo", "private-session", "turn", "TURN_COMPLETED", "")
    assert not order.report(e, "demo")["advice"]
