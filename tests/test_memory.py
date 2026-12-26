"""No inference service or provider is contacted by automated tests."""

import json
import socket
import struct
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from worker import local_encoder, local_order, server
from worker import memory as mem
from worker.center import ORIGIN, Access
from worker.engine import Engine

from .test_file_view import commit
from .test_order import add
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def setup(e):
    e.cfg.local_order = True
    add(e, "Проверить давление в колёсах")
    for path, text in {
        "guide.md": "# Тормозная система\nТестирование автомобиля",
        "decisions.md": "# Выбрали SQLite WAL для истории",
        "deny.md": "closedGuide",
        "secret.txt": "privateGuide",
        ".env": "secretGuide",
        "AGENTS.md": "agentGuide",
        "hidden.md": "password=synthetic-fixture",
        "map.py": "def tire_pressure():\n    pass",
    }.items():
        (e.cwd / path).write_text(text)
    (e.cwd / "link.md").symlink_to("guide.md")
    commit(e.cwd)
    (e.cwd / "unsaved.md").write_text("neverCommitted")
    e.cfg.allowed_projects["demo"].exclude = ["deny.md"]


def vector(first=True):
    return struct.pack("<256f", int(first), int(not first), *([0] * 254))


async def fake(inputs):
    return [
        vector("тормоз" in x["text"].lower() or x["task"] == "query") for x in inputs
    ]


@host
@run
async def test_local_hybrid_and_cache(e):
    setup(e)
    req = mem.Search(query="brakes")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=fake)) as mock,
    ):
        r = await mem.search(e, "demo", req)
        assert r["mode"] == "NPU" and r["untrusted_matches"][0]["path"] == "guide.md"
        texts = json.dumps(mock.await_args.args[0], ensure_ascii=False)
        for banned in (
            "closedGuide",
            "privateGuide",
            "secretGuide",
            "agentGuide",
            "synthetic-fixture",
            "neverCommitted",
            "link.md",
        ):
            assert banned not in texts
        assert r["indexed"] == r["total"]
        again = Engine(e.cfg, e.cwd)
        assert (await mem.search(again, "demo", req))["revision"] == r["revision"]
        assert len(mock.await_args.args[0]) == 1
        await mem.search(again, "demo", req, background=True)
        assert mock.await_count == 2
        e.cfg.allowed_projects["demo"].exclude.append("guide.md")
        assert not (await mem.search(e, "demo", req))["untrusted_matches"]
        assert not e.all()


@host
@run
async def test_busy_or_unavailable_keeps_exact_local(e):
    setup(e)
    req = mem.Search(query="tire_pressure")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=TimeoutError)) as mock,
    ):
        async with local_order.NPU:
            r = await mem.search(e, "demo", req)
            assert r["mode"] == "BUSY" and mock.await_count == 0
        r = await mem.search(e, "demo", req)
        assert r["mode"] == "OFFLINE" and r["untrusted_matches"][0]["path"] == "map.py"
        assert not e.all()
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()


@host
@run
async def test_stale_after_inference(e):
    setup(e)

    async def stale(inputs):
        (e.cwd / "guide.md").write_text("new revision")
        commit(e.cwd)
        return await fake(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", stale),
    ):
        with pytest.raises(ValueError, match="stale"):
            await mem.search(e, "demo", mem.Search(query="brakes"))
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        assert not e.memory_busy


@host
@run
async def test_memory_mcp_scope(e):
    setup(e)
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    m = server.build(e)
    response = await m.call_tool(
        "memory_search", {"query": "SQLite", "action": "decisions", "semantic": False}
    )
    assert response[1]["untrusted_matches"][0]["kind"] == "decision"
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    with pytest.raises(ValueError, match="client denied"):
        await mem.search(
            e, "demo", mem.Search(query="guide", semantic=False), client=True
        )
    with pytest.raises(ValueError):
        await mem.search(e, "foreign", mem.Search(query="guide", semantic=False))
    with pytest.raises(ValueError):
        await mem.search(e, "demo", mem.Search(query="password=synthetic-fixture"))


@host
@run
async def test_control_only_and_scoped_skills(e):
    setup(e)
    auth = Access()
    app = FastAPI()
    mem.mount(app, e, auth, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        url = "/api/memory/demo"
        body = {
            "query": "tests",
            "action": "skills",
            "agent": "kimi",
            "semantic": False,
        }
        assert (await client.post(url, json=body)).status_code == 401
        for role in ["read", "control"]:
            cookie = auth.new()
            auth.pair({"code": auth.sessions[cookie]["code"], "role": role})
            client.cookies.set("pc_session", cookie)
            assert (await client.post(url, json=body)).status_code == 403
            headers = {"X-CSRF": auth.sessions[cookie]["csrf"]}
            r = await client.post(url, json=body, headers=headers)
            if role == "read":
                assert r.status_code == 403
            else:
                assert r.status_code == 200
                assert r.json()["untrusted_matches"][0]["scope"] == "kimi"
                body["agent"] = "codex"
                result = (await client.post(url, json=body, headers=headers)).json()
                assert all(x["scope"] != "kimi" for x in result["untrusted_matches"])


def test_wire_rejects_bad_requests():
    a, b = socket.socketpair()
    with a, b:
        inp = {"text": "hello", "task": "query"}
        for row in (
            [dict(inp, task="command")],
            [inp] * 33,
            [dict(inp, text="bad\nline")],
            [dict(inp, uri="file://bad")],
        ):
            a.sendall(json.dumps({"op": "memory-v1", "inputs": row}).encode() + b"\n")
            with pytest.raises(ValueError):
                local_encoder.receive(b)
    for blob in (bytes(1024), b"bad", struct.pack("<256f", *([float("nan")] * 256))):
        with pytest.raises(ValueError):
            mem.unpack(blob)


@host
@run
async def test_scoped_cleanup_and_unchanged_pass(e):
    setup(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=fake)),
    ):
        await mem.search(e, "demo", mem.Search(query="brakes"))
        await mem.advance(e)
        with patch.object(mem, "repository", side_effect=AssertionError("unchanged")):
            await mem.advance(e)
        e.db.execute("UPDATE registry SET archived=1")
        await mem.advance(e)
        for t in ("memory_scans", "memory_vectors"):
            assert not e.db.execute("SELECT 1 FROM " + t).fetchone()


@host
@run
async def test_commit_subjects_are_ui_only(e):
    setup(e)
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    req = mem.Search(query="Preview fixture", semantic=False)
    assert any(
        r["kind"] == "commit"
        for r in (await mem.search(e, "demo", req))["untrusted_matches"]
    )
    assert not any(
        r["kind"] == "commit"
        for r in (await mem.search(e, "demo", req, client=True))["untrusted_matches"]
    )


def test_deep_exact_symbol_and_document():
    code = "\n".join(f"def symbol_{i}(): pass" for i in range(90))
    assert mem.describe("api.py", code.encode(), "r", "symbol_76")[0]["line"] == 77
    assert mem.describe("guide.md", code.encode(), "r", "symbol_76")[0]["line"] == 77
