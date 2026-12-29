"""Paired adapter mechanics. All source, telemetry and HTTP responses are synthetic."""

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from worker import strata, trees
from worker import strata_mode as sm
from worker import strata_pair as pair
from worker.center import ORIGIN, app_for

from .test_file_view import commit
from .test_memory import setup
from .test_strata import answer
from .test_strata_mode import Inference, make, status
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

GOOD = {"answer": "SQLite WAL", "sources": [{"source": 1, "quote": "SQLite WAL"}]}
EMPTY = {"answer": "", "sources": []}


class Peer(Inference):
    def __init__(self, e, *, prepare=True):
        if prepare:
            setup(e)
        e.daemon = True
        super().__init__(make(e))
        self.frame = status()
        self.live = {"queued": 0, "state": "idle"}
        self.bodies = []
        self.responses = []
        self.after = None

    def http(self, request):
        response = super().http(request)
        if request.url.path != strata.CHAT or self.code != 200:
            return response
        self.bodies.append(json.loads(request.content))
        if self.after:
            self.after()
        msg = answer()
        raw = self.responses.pop(0) if self.responses else GOOD
        choice = msg["choices"][0]
        if raw is None:
            choice["finish_reason"] = "length"
        choice["message"]["content"] = json.dumps(raw) if raw is not None else None
        msg["usage"] = {
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
        return httpx.Response(200, json=msg)


def operation(e, **kwargs):
    return pair.Pair.model_validate(
        {
            "protocol": pair.PROTOCOL,
            "project": "demo",
            "id": "caseone",
            "revision": trees.head(e.cwd),
            "paths": ["decisions.md"],
            "series": "a" * 32,
            "position": 0,
            "confirmed": True,
            "independent_rights": True,
            "query": "SQLite для истории",
            "expected": {
                "answers": ["SQLite WAL", "hidden-oracle"],
                "required": [{"path": "decisions.md", "line": 1}],
                "no_answer": False,
            },
        }
        | kwargs
    )


async def submit(e, peer, op, connected=lambda: True):
    with patch.object(sm, "command", side_effect=peer.command):
        return await pair.evaluate(e, op, lambda: None, connected)


@host
@run
async def test_pair(e):
    peer = Peer(e)
    op = operation(e)
    result = await submit(e, peer, op)
    assert result["sources"] == 1 and not result["cached"]
    assert [b["reasoning_effort"] for b in peer.bodies] == ["none", "high"]
    assert all(
        "hidden-oracle" not in json.dumps(b)
        and "caseone" not in json.dumps(b)
        and "tools" not in b
        for b in peer.bodies
    )
    assert peer.bodies[0] | {"reasoning_effort": "high"} == peer.bodies[1]
    for arm in result["arms"].values():
        assert len(arm) == 1 and arm[0]["outcome"] == "EXACT", result
        assert arm[0]["posts"] == 1 and arm[0]["reasoning_tokens"] == 3
    assert (await submit(e, peer, op)) == result | {"cached": True}
    assert peer.posts == 2
    for row in e.db.execute("SELECT body FROM lab_objects WHERE kind='strata_pair'"):
        assert not any(
            term in row[0] for term in ["SQLite", "decisions.md", "hidden-oracle"]
        )


@host
@run
async def test_bad_output_single_blind_correction(e):
    peer = Peer(e)
    peer.responses = [
        [],
        GOOD,
        GOOD | {"sources": [{"source": 1, "quote": "no match"}]},
        [],
    ]
    result = await submit(e, peer, operation(e, position=1))
    assert result["order"] == ["high", "none"]
    assert [[v["outcome"] for v in result["arms"][key]] for key in result["order"]] == [
        ["FORMAT", "EXACT"],
        ["EVIDENCE", "FORMAT"],
    ]
    assert peer.posts == 4
    first, second, third, fourth = peer.bodies
    assert (
        first["messages"] == third["messages"]
        and second["messages"] == fourth["messages"]
    )
    assert first["messages"][-1] == second["messages"][-1]
    assert "hidden-oracle" not in str(peer.bodies)


@host
@run
async def test_refusal_length_or_wrong_value_are_not_retried(e):
    peer = Peer(e)
    peer.responses = [None, EMPTY, GOOD, EMPTY]
    result = await submit(e, peer, operation(e))
    assert [a[0]["outcome"] for a in result["arms"].values()] == ["LENGTH", "REFUSED"]
    result = await submit(
        e,
        peer,
        operation(
            e,
            position=1,
            query="истории SQLite WAL",
            expected={"no_answer": True, "answers": [], "required": []},
        ),
    )
    assert [a[0]["outcome"] for a in result["arms"].values()] == [
        "VALUE_MISMATCH",
        "CORRECT_REFUSAL",
    ]
    assert peer.posts == 4


@host
@run
async def test_no_evidence_no_model(e):
    peer = Peer(e)
    result = await submit(e, peer, operation(e, query="zzunknownword"))
    assert not result["sources"] and not result["arms"] and not peer.endpoints


@host
@run
async def test_stop_after_disconnect_and_do_not_replay(e):
    peer = Peer(e)
    op = operation(e)

    with pytest.raises(ValueError):
        await submit(e, peer, op, lambda: not peer.posts)
    assert peer.posts == 1
    with pytest.raises(ValueError):
        await submit(e, peer, op)
    assert peer.posts == 1
    assert (
        json.loads(
            e.db.execute(
                "SELECT body FROM lab_objects WHERE kind='strata_pair'"
            ).fetchone()[0]
        )["status"]
        == "INTERRUPTED"
    )


@host
@run
async def test_stop_when_head_moves(e):
    peer = Peer(e)

    def advance():
        (e.cwd / "guide.md").write_text("new version")
        commit(e.cwd)

    peer.after = advance
    op = operation(e)
    with pytest.raises(ValueError):
        await submit(e, peer, op)
    assert peer.posts == 1 and trees.head(e.cwd) != op.revision


@host
@run
async def test_no_new_series_or_relabel(e):
    peer = Peer(e)
    op = operation(e)
    await submit(e, peer, op)
    for change in (
        {"position": 1},
        {"series": "b" * 32},
        {"query": op.query.upper(), "position": 2},
        {"id": "another"},
    ):
        with pytest.raises(ValueError):
            await submit(e, peer, operation(e, **change))
    assert peer.posts == 2


@host
@run
async def test_control_only(e):
    peer = Peer(e)
    data = operation(e).model_dump()
    url = "/api/lab/demo/strata-pair"
    async with httpx.AsyncClient(
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
        transport=httpx.ASGITransport(app=app_for(e)),
    ) as client:
        for role in ("read", "control"):
            client.cookies.clear()
            reg = (await client.post("/api/session", json={})).json()
            e.pair({"role": role, "code": reg["code"]})
            assert (await client.post(url, json=data)).status_code == 403
        client.headers["x-csrf"] = (await client.post("/api/session", json={})).json()[
            "csrf"
        ]
        with patch.object(sm, "command", side_effect=peer.command):
            for bad in (
                {"confirmed": False},
                {"independent_rights": False},
                {"project": "other"},
                {"revision": "a" * 40},
                {"effort": "high"},
                {"paths": ["decisions.md", "../guide.md"]},
                {"paths": ["decisions.md", "deny.md"]},
            ):
                response = await client.post(url, json=data | bad)
                assert response.status_code == 409 and "SQLite" not in response.text
            assert not peer.endpoints
            response = await client.post(url, json=data)
            assert response.status_code == 200 and "hidden-oracle" not in response.text
            assert peer.posts == 2


@host
@run
async def test_empty_controls_and_misses_have_separate_denominators(e):
    peer = Peer(e)
    a = await submit(e, peer, operation(e, query="unknownx"))
    b = await submit(
        e,
        peer,
        operation(
            e,
            position=1,
            query="unknowny",
            expected={"no_answer": True, "answers": [], "required": []},
        ),
    )
    assert (
        a["retrieval"] == "RETRIEVAL_MISS" and b["retrieval"] == "NO_EVIDENCE_CONTROL"
    )
    assert not peer.endpoints


@host
@run
async def test_node_block_and_access_withdrawal(e):
    peer = Peer(e)
    op = operation(e)
    peer.frame = status(mode="gaming", game=True)
    with pytest.raises(ValueError):
        await submit(e, peer, op)
    assert not peer.posts
    peer.frame = status()
    peer.after = lambda: setattr(
        e.cfg.allowed_projects["demo"], "strata_readonly", False
    )
    with pytest.raises(ValueError):
        await submit(e, peer, op)
    assert peer.posts == 1


@host
@run
async def test_receipt_tampering(e):
    peer = Peer(e)
    op = operation(e)
    await submit(e, peer, op)
    e.db.execute(
        "UPDATE lab_objects SET body=json_set(body,'$.result.metrics.sources',100) WHERE kind='strata_pair'"
    )
    with pytest.raises(ValueError, match="invalid result"):
        await submit(e, peer, op)
    assert peer.posts == 2


@host
@run
async def test_busy_sample_during_own_post(e):
    peer = Peer(e)
    peer.after = lambda: setattr(peer.node, "status", status(active=1, mode="busy"))
    result = await submit(e, peer, operation(e))
    assert len(result["arms"]) == 2 and peer.posts == 2


@host
@run
async def test_real_asgi_disconnect_during_first_generation(e):
    peer = Peer(e)
    peer.responses = [[]]
    app = app_for(e)
    async with httpx.AsyncClient(
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
        transport=httpx.ASGITransport(app=app),
    ) as client:
        reg = (await client.post("/api/session", json={})).json()
        e.pair({"role": "control", "code": reg["code"]})
        client.headers["x-csrf"] = (await client.post("/api/session", json={})).json()[
            "csrf"
        ]
        req = client.build_request(
            "POST", "/api/lab/demo/strata-pair", json=operation(e).model_dump()
        )
        scope = {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": req.url.path,
            "headers": [(k.lower(), v) for k, v in req.headers.raw],
            "query_string": b"",
            "http_version": "1.1",
            "client": ("127.0.0.1", 12345),
        }
        messages = asyncio.Queue()
        messages.put_nowait(
            {"type": "http.request", "body": req.content, "more_body": False}
        )
        peer.after = lambda: messages.put_nowait({"type": "http.disconnect"})

        async def send(_message):
            pass

        with patch.object(sm, "command", side_effect=peer.command):
            await asyncio.wait_for(app(scope, messages.get, send), 5)
        assert peer.posts == 1
        assert (
            json.loads(
                e.db.execute(
                    "SELECT body FROM lab_objects WHERE kind='strata_pair'"
                ).fetchone()[0]
            )["status"]
            == "INTERRUPTED"
        )


@host
@run
async def test_invalid_reference_preflight(e):
    peer = Peer(e)
    op = operation(e)
    op.expected.required[0].line = 999
    with pytest.raises(ValueError, match="outside file"):
        await submit(e, peer, op)
    assert (
        not peer.endpoints
        and not e.db.execute(
            "SELECT 1 FROM lab_objects WHERE kind='strata_pair'"
        ).fetchone()
    )


@host
@run
async def test_unknown_usage_not_zero_and_empty_not_discarded(e):
    peer = Peer(e)
    original = peer.http

    def empty(request):
        response = original(request)
        if request.url.path != strata.CHAT:
            return response
        envelope = response.json()
        if peer.posts == 1:
            envelope["choices"][0]["message"]["content"] = ""
        if peer.posts == 2:
            envelope["usage"]["completion_tokens_details"]["reasoning_tokens"] = 0
        else:
            del envelope["usage"]
        return httpx.Response(200, json=envelope)

    peer.node.adapter.client = strata.Client(
        "test-nonsecret-invalid", transport=httpx.MockTransport(empty)
    )
    result = await submit(e, peer, operation(e))
    first, second = result["arms"]["none"]
    assert first["outcome"] == "FORMAT" and first["reasoning_tokens"] is None
    assert second["outcome"] == "EXACT" and second["reasoning_tokens"] == 0
    assert first["budget_peak"] > 0 and peer.posts == 3


@host
@run
async def test_local_refusal_does_not_consume_pair(e):
    from worker import lab_capacity, lab_workloads

    peer = Peer(e)
    op = operation(e)
    for mode, drain in (("GAMING", False), ("RENDERING", False), ("DEVELOPMENT", True)):
        lab_capacity.configure(e, mode, drain)
        with pytest.raises(ValueError):
            await submit(e, peer, op)
        assert not peer.posts and not e.all() and not e.reserved
        assert not e.db.execute(
            "SELECT 1 FROM lab_objects WHERE kind='strata_pair'"
        ).fetchone()
        assert not e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE tag LIKE 'strata1:%'"
        ).fetchone()
    lab_capacity.configure(e, "DEVELOPMENT", False)
    with e.slot("BALANCED"), pytest.raises(ValueError):
        await submit(e, peer, op)
    assert not peer.posts and not lab_workloads.occupied(e)
    result = await submit(e, peer, op)
    assert not result["cached"] and peer.posts == 2
    assert (await submit(e, peer, op))["cached"] and peer.posts == 2


@host
@run
async def test_local_admission_timeout_never_quarantines_remote(e):
    peer = Peer(e)
    op = operation(e)
    with (
        patch.object(pair, "acquire", side_effect=TimeoutError),
        pytest.raises(ValueError),
    ):
        await submit(e, peer, op)
    assert peer.posts == 0 and not e.reserved
    assert e.providers.pool(e.providers.adapters["strata"])["state"] == "CLOSED"
    result = await submit(e, peer, op)
    assert not result["cached"] and peer.posts == 2
