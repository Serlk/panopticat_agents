"""Private mail and worker signals on disposable local projects."""

import asyncio
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from worker import coordination as co
from worker import ipc, observe
from worker.engine import Engine, client_dir
from worker.server import build

from .test_file_view import commit
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def setup(e):
    e.daemon = True
    configure(e, Fake("codex"), Fake("kimi"))
    e.register(e.cwd, "demo")


def hook(e, agent, turn="first", event="UserPromptSubmit", sid=None):
    with patch.object(co, "origin", return_value=agent):
        return observe.record(
            e, e.cwd, {"kind": event, "session": sid or agent, "turn": turn}, peer_pid=1
        )


async def api(e, agent, action, **kw):
    token = co.peer.set(agent)
    try:
        return await co.dispatch(e, co.Request(action=action, **kw))
    finally:
        co.peer.reset(token)


async def letter(e):
    setup(e)
    hook(e, "alice")
    hook(e, "bob")
    a = await api(e, "alice", "peers")
    b = await api(e, "bob", "peers")
    assert a["peers"][0]["recipient"] == b["self"]
    return {
        "key": "message-1",
        "kind": "interface",
        "revision": a["revision"],
        "recipient": b["self"],
        "note": "Contract uses field revision",
    }


@run
async def test_exchange_restart_redelivery_replies_and_separate_ack(e):
    q = await letter(e)
    result = await api(e, "alice", "send", **q)
    i = result["seq"]
    assert (await api(e, "alice", "send", **q))["duplicate"]
    with pytest.raises(ValueError):
        await api(e, "alice", "send", **(q | {"note": "different"}))
    assert not (await api(e, "alice", "read"))["items"]
    with pytest.raises(ValueError):
        await api(e, "bob", "ack", ids=[i])
    first = (await api(e, "bob", "read"))["items"][0]
    assert first["untrusted_note"] == q["note"] and first["seq"] == i
    second = Engine(e.cfg, e.cwd)
    second.daemon = True
    try:
        assert (await api(second, "bob", "read"))["items"] == [first]
        reply = await api(
            second,
            "bob",
            "send",
            **(
                q
                | {
                    "recipient": first["peer"],
                    "reply_to": i,
                    "note": "Confirmed input shape",
                }
            ),
        )
        assert reply["thread"] == i
        with pytest.raises(ValueError):
            await api(second, "bob", "ack", ids=[i, reply["seq"]])
        assert (await api(second, "bob", "read"))["items"] == [first]
        for _ in range(2):
            await api(second, "bob", "ack", ids=[i])
        assert not (await api(e, "bob", "read"))["items"]
        assert (await api(e, "alice", "sent"))["items"][0]["ack"]
        assert (await api(e, "alice", "read"))["items"][0]["thread"] == i
        hook(e, "alice", event="Stop")
        with pytest.raises(ValueError):
            await api(e, "alice", "read")
        assert hook(e, "alice", "second")["pending"] == 1
        hook(e, "alice", "second", "SessionEnd")
        with pytest.raises(ValueError):
            await api(e, "alice", "read")
        rows = [
            tuple(r)
            for r in e.db.execute(
                "SELECT event_type,sanitized_payload FROM events WHERE source='coordination'"
            )
        ]
        assert len(rows) == 3 and q["note"] not in json.dumps(rows)
    finally:
        second.db.close()


@run
async def test_revision_revocation_ambiguity_forgery_and_expiry(e):
    q = await letter(e)
    with pytest.raises(ValueError):
        await api(e, None, "read")
    for args in [
        {"sender": "alice"},
        {"note": "password=synthetic-secret"},
        {"note": "https://invalid"},
        {"note": "<script>"},
    ]:
        with pytest.raises(ValueError):
            await api(e, "alice", "send", **(q | args))
    await api(e, "alice", "send", **q)
    hook(e, "alice", "second", sid="multiplex")
    with pytest.raises(ValueError):
        await api(e, "alice", "read")
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    with pytest.raises(ValueError):
        await api(e, "bob", "read")
    e.cfg.allowed_projects["demo"].providers = ["codex", "kimi"]
    (e.cwd / "new.py").write_text("pass\n")
    commit(e.cwd)
    data = (await api(e, "bob", "read"))["items"][0]
    assert co.pending(e, "demo", "bob") == 0
    assert data["stale"] and "untrusted_note" not in data
    e.db.execute("UPDATE coord_mail SET expires=0")
    assert not (await api(e, "bob", "read"))["items"]


@run
async def test_project_boundary_and_cursor(e):
    q = await letter(e)
    for n in range(16):
        await api(e, "alice", "send", **(q | {"key": f"message-{n}"}))
    with pytest.raises(ValueError, match="busy"):
        await api(e, "alice", "send", **(q | {"key": "overflow"}))
    first = await api(e, "bob", "read")
    assert (
        len(first["items"]) == 16
        and not (await api(e, "bob", "read", after=first["after"]))["items"]
    )
    other = e.cwd.parent / "sibling"
    shutil.copytree(e.cwd, other)
    e.cfg.allowed_projects["sibling"] = e.cfg.allowed_projects["demo"].model_copy(
        update={"path": str(other)}
    )
    e.register(other, "sibling")
    token = client_dir.set(other)
    try:
        with pytest.raises(ValueError):
            await api(e, "bob", "read")
        hook(e, "bob", "second")
        assert not (await api(e, "bob", "read"))["items"]
        assert not (await api(e, "bob", "peers"))["peers"]
    finally:
        client_dir.reset(token)


@run
async def test_ipc_auth_mcp_and_no_sender_from_request(e):
    setup(e)
    sock = e.cwd.parent / "rpc"
    original = Path.cwd()
    os.chdir(e.cwd)
    try:
        async with await ipc.listen(e, sock, reload=False):
            with patch.object(ipc, "address", return_value=sock):
                m = build(None)

                async def request(action, **kw):
                    return (
                        await m.call_tool(
                            "project_coordination",
                            {"request": {"action": action, **kw}},
                        )
                    )[1]

                with pytest.raises(ToolError):
                    await request("peers")
                with patch.object(co, "origin", return_value="alice"):
                    await ipc.call(
                        "observe",
                        {"kind": "UserPromptSubmit", "session": "alice", "turn": "one"},
                    )
                    a = await request("peers")
                with patch.object(co, "origin", return_value="bob"):
                    await ipc.call(
                        "observe",
                        {"kind": "UserPromptSubmit", "session": "bob", "turn": "two"},
                    )
                    await request(
                        "send",
                        key="request-1",
                        recipient=a["self"],
                        revision=a["revision"],
                        kind="dependency",
                        note="Question about input format",
                    )
                    with pytest.raises(ToolError):
                        await request("read", sender=a["self"])
                with patch.object(co, "origin", return_value="alice"):
                    assert (await request("read"))["items"][0][
                        "category"
                    ] == "dependency"
    finally:
        os.chdir(original)


@host
@run
async def test_delegation_attempt_signals_only(e):
    setup(e)
    turn = hook(e, "alice")
    info = await api(e, "alice", "peers")
    gate = asyncio.Event()
    entered = asyncio.Event()
    replies = []

    async def work(cfg, folder, prompt, sid, execute):
        entered.set()
        await gate.wait()
        replies.append(await execute("cat app.py"))
        replies.append(await execute("cat app.py"))
        return "fixture", {"summary": "No edits"}, 1

    configure(e, Fake("codex"), Fake("kimi", work))
    token = co.peer.set("alice")
    try:
        m = build(e)
        task = (
            await m.call_tool(
                "project_delegate",
                {
                    "kind": "task",
                    "chat_ref": turn["new"],
                    "provider": "kimi",
                    "task": "Check app",
                    "criteria": ["Check arithmetic"],
                    "paths": ["app.py"],
                },
            )
        )[1]
        i = task["task_id"]
        await asyncio.wait_for(entered.wait(), 5)
        t = e.get(i)
        assert t["coord_owner"] == info["self"]
        args = {
            "job": i,
            "revision": info["revision"],
            "key": "signal-1",
            "kind": "blocked",
        }
        with pytest.raises(ValueError):
            await api(e, "alice", "signal", note="extra", **args)
        await api(e, "alice", "signal", **args)
        assert not await co.notices(e, t | {"static_read": True})
        assert not await co.notices(e, t | {"attempts": t["attempts"] * 2})
        assert not await co.notices(e, t | {"owner": "codex"})
        gate.set()
        await e.live[i]
        assert replies[0]["untrusted_coordination"] == ["blocked"]
        assert "untrusted_coordination" not in replies[1]
        assert not e.get(i).get("approval")
    finally:
        gate.set()
        co.peer.reset(token)


@run
async def test_commit_between_snapshot_and_delivery(e):
    q = await letter(e)
    await api(e, "alice", "send", **q)
    original = co.memory.bounded_read
    calls = []

    async def raced(fn, *args):
        value = await original(fn, *args)
        if not calls:
            calls.append(True)
            (e.cwd / "new.py").write_text("pass")
            commit(e.cwd)
        return value

    with (
        patch.object(co.memory, "bounded_read", side_effect=raced),
        pytest.raises(ValueError, match="revision changed"),
    ):
        await api(e, "bob", "read")
    assert e.db.execute("SELECT delivered FROM coord_mail").fetchone()[0] is None
    assert co.pending(e, "demo", "bob") == 0


@run
async def test_unverified_telemetry_neither_binds_nor_revokes(e):
    setup(e)
    observe.record(
        e, e.cwd, {"kind": "UserPromptSubmit", "session": "alice", "turn": "first"}
    )
    assert not co.member(e, "demo", "alice")
    hook(e, "alice")
    actual = co.member(e, "demo", "alice")
    assert actual and (await api(e, "alice", "peers"))["turn"] == actual[1]
    observe.record(e, e.cwd, {"kind": "Stop", "session": "alice", "turn": "first"})
    assert co.member(e, "demo", "alice") == actual
    hook(e, "alice", event="Stop")
    assert not co.member(e, "demo", "alice")
    hook(e, "alice")
    assert not co.member(e, "demo", "alice")


@run
async def test_profile_change_and_historical_restore_do_not_revive_mail(e):
    from worker import lab_backup

    q = await letter(e)
    await api(e, "alice", "send", **q)
    e.cfg.allowed_projects["demo"].exclude.append("private")
    assert co.member(e, "demo", "alice") is None
    hook(e, "alice", "again")
    assert not (await api(e, "alice", "peers"))["peers"]
    with pytest.raises(ValueError):
        await api(e, "bob", "read")
    restored = Engine(e.cfg, e.cwd)
    try:
        lab_backup.restrict_restored(e, restored)
        for table in ("coord_members", "coord_mail"):
            assert not restored.db.execute(f"SELECT 1 FROM {table}").fetchone()
    finally:
        restored.db.close()
