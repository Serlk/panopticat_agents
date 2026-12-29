import asyncio
import json
import os
import socket
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import observe as hook
from worker import board, center, ipc
from worker.server import build

from .test_file_view import commit
from .test_providers import Fake, configure
from .test_strata import answer, tool
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@run
async def test_chat_context(e):
    e.daemon = True
    e.register(e.cwd, "demo")
    configure(e, Fake("codex"))
    sock = Path.home() / ".cache/codex-tmp" / ("chat-" + str(os.getpid()) + ".sock")
    with (
        patch.object(ipc, "address", return_value=sock),
        patch.object(Path, "cwd", return_value=e.cwd),
    ):
        async with await ipc.listen(e, sock, reload=False):
            m = build(None)

            async def submit(session, turn, kind="UserPromptSubmit"):
                return await ipc.call(
                    "observe", {"kind": kind, "turn": turn, "session": session}
                )

            # Exercise the actual sync hook against a disposable Unix socket.
            wire = socket.socket

            class Local(wire):
                def connect(self, address):
                    super().connect(str(sock))

            with patch.object(hook.socket, "socket", Local):
                response = await asyncio.to_thread(
                    hook.send,
                    {
                        "hook_event_name": "UserPromptSubmit",
                        "cwd": str(e.cwd),
                        "turn_id": "turn",
                        "session_id": "hook-session",
                        "prompt": "never-copy",
                    },
                )
                assert (
                    response["hookSpecificOutput"]["hookEventName"]
                    == "UserPromptSubmit"
                )
                assert not await asyncio.to_thread(
                    hook.send,
                    {"hook_event_name": "UserPromptSubmit", "agent_id": "nested"},
                )
            assert "never-copy" not in json.dumps([response, e.events()])
            one = await submit("a", "first")
            two = await submit("b", "first")
            assert one["new"] != two["new"]
            for hint in (one, two):
                await m.call_tool(
                    "project_progress",
                    {"key": hint["new"], "stage": "testing", "title": "Fixture"},
                )
            assert not await submit("b", "first", "Stop")
            assert not await submit("a", "first", "Interrupt")
            for name, hint in [("a", one), ("b", two)]:
                msg = await submit(name, "second")
                assert (
                    msg["previous"] == hint["new"]
                    and msg["version"] == 1
                    and msg["phase"] == "testing"
                )
                context = hook.hook_context({"ok": True, "result": msg})[
                    "hookSpecificOutput"
                ]["additionalContext"]
                assert hint["new"] in context and "Fixture" not in context
            await m.call_tool(
                "project_progress",
                {"key": one["new"], "stage": "done", "title": "Fixture", "version": 1},
            )
            assert "previous" not in await submit("a", "third")
            assert (await submit("b", "third"))["previous"] == two["new"]
            assert (
                len(
                    [x for x in board.project_tasks(e, []) if x["source"] == "progress"]
                )
                == 2
            )
            assert not list(e.all())
            e.cfg.allowed_projects["demo"].providers = ["kimi"]
            assert not await submit("a", "no-access")
    for x in (None, {}, {"ok": True, "result": {"new": "bad-injection"}}):
        assert not hook.hook_context(x)


def files(e):
    e.register(e.cwd, "demo")
    (e.cwd / "src").mkdir()
    (e.cwd / "src/item.py").write_text("print(17)\n")
    (e.cwd / "src2").mkdir()
    (e.cwd / "src2/other.py").write_text("do not share")
    commit(e.cwd)
    (e.cwd / "src/private.py").write_text("untracked")
    (e.cwd / "src/item.py").write_text("dirty")
    return {
        "paths": [str(e.cwd / "src")],
        "task": "Inspect folder",
        "criteria": ["check item"],
    }


@host
@run
async def test_handoff_kimi(e):
    args = files(e)

    async def work(cfg, folder, prompt, sid, execute):
        result = await execute(
            "test ! -e src/private.py && test ! -e src2 && test ! -e app.py && cat src/item.py && echo new >src/new.txt"
        )
        assert result["code"] == 0 and "print(17)" in result["output"]
        return None, {"summary": "ok"}, 5

    agent = Fake("kimi", work)
    configure(e, Fake("codex"), agent)
    m = build(e)

    async def task(**options):
        return (
            await m.call_tool(
                "project_delegate", dict(args, provider="kimi", kind="task") | options
            )
        )[1]["task_id"]

    for paths in [["/etc"], ["../src"], [".", "src"], [".env"], ["src/../src2"], []]:
        with pytest.raises(ToolError):
            await task(paths=paths)
    i = await task()
    await e.live[i]
    t = e.task(i)
    assert (
        t["status"] == "REVIEW_PENDING"
        and t["owner"] == "kimi"
        and t["changed"] == ["src/new.txt"]
    )
    a, b = e.data(t)
    assert a["app.py"] == b["app.py"] and not (e.cwd / "src/new.txt").exists()
    assert (e.cwd / "src/item.py").read_text() == "dirty"
    e.cfg.allowed_projects["demo"].exclude.append("src/item.py")
    with pytest.raises(ValueError, match="scope policy"):
        e.task(i)


@host
@run
async def test_scoped_retry_and_filtered(e):
    args = files(e)
    (e.cwd / "src/link").symlink_to("/outside")
    (e.cwd / "src/access.py").write_text("password=secret-example-string")
    commit(e.cwd)

    async def run_job(cfg, folder, prompt, sid, execute):
        x = await execute(
            "test ! -e src/access.py && test ! -e src/link && test ! -e app.py && echo ok >src/file"
        )
        assert x["code"] == 0
        return None, {"summary": "ok"}, 1

    agent = Fake("kimi")
    configure(e, Fake("codex"), agent)
    m = build(e)
    i = (
        await m.call_tool("project_delegate", dict(args, provider="kimi", kind="task"))
    )[1]["task_id"]
    await e.live[i]
    assert e.task(i)["status"] == "FAILED"
    agent.action = run_job
    center.perform(e, center.Action(action="retry", id=i))
    j = e.task(i)["retry_id"]
    await e.live[j]
    t = e.task(j)
    assert t["shared_scope"] and t["status"] == "REVIEW_PENDING" and t["omitted"]
    with pytest.raises(ValueError, match="incomplete snapshot"):
        e.apply(j, t["result_revision"])


@host
@run
async def test_strata_per_task_grant(e):
    args = files(e)
    (e.cwd / "src/long name.py").write_text("a" * 4096 + "next-page")
    from worker import trees

    trees.git(e.cwd, "add", "src/long name.py")
    trees.git(
        e.cwd,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-qm",
        "pagination",
    )
    e.cfg.strata.enabled = True
    p = e.cfg.allowed_projects["demo"]
    p.providers = ["codex", "kimi"]
    e.cfg.allowed_projects["demo"] = p.model_validate(
        p.model_dump(exclude={"strata_readonly"})
    )
    a = e.providers.adapters["strata"]
    a.checked = time.monotonic()
    a.health = "CONFIGURED"

    class Client:
        async def inspect(self):
            return {"state": "idle", "queued": 0}

        async def request(self, path, body, effects):
            if not effects:
                return answer(
                    tool(args='{"path":"/work/src/long name.py","offset":4096}')
                )
            assert (
                "next-page" in body["messages"][-1]["content"]
                and "aaaa" not in body["messages"][-1]["content"]
            )
            return answer()

    a.client = Client()
    m = build(e)
    data = dict(args, provider="strata")
    assert not e.providers.strata_allowed("demo")
    with pytest.raises(ToolError, match="read-only"):
        await m.call_tool("project_delegate", data | {"kind": "task"})
    i = (await m.call_tool("project_delegate", data))[1]["task_id"]
    await e.live[i]
    t = e.task(i)
    assert t["status"] == "COMPLETED" and t["local_only"] and t["read_index"]
    assert set(e.data(t)[0]) == {"src/item.py", "src/long name.py"}
    assert not e.providers.strata_allowed("demo") and not e.providers.read(
        "strata-root/demo"
    )
    assert (await m.call_tool("kimi_status", {"task_id": i}))[1][
        "summary"
    ] == "inspected"
    e.providers.save("strata-root/demo", revoked=True)
    with pytest.raises(ToolError):
        await m.call_tool("project_delegate", data)


@host
@run
async def test_default_chat_delegation(e):
    from worker.observe import record

    args = files(e)
    a, b = Fake("codex"), Fake("kimi")
    configure(e, a, b)
    hint = record(
        e, e.cwd, {"kind": "UserPromptSubmit", "session": "chat", "turn": "one"}
    )
    m = build(e)
    data = {**args, "chat_ref": hint["new"], "category": "source_analysis"}

    async def send(**changes):
        return (await m.call_tool("project_delegate", data | changes))[1]["task_id"]

    i = await send()
    await e.live[i]
    t = e.task(i)
    assert t["status"] == "COMPLETED" and t["shared_scope"]
    assert center.view(t)["origin_turn"] == "turn-" + hint["new"][5:]
    assert i == await send() and len(a.calls) + len(b.calls) == 1
    with pytest.raises(ToolError, match="unknown chat"):
        await send(chat_ref="chat-000000000000")
    with pytest.raises(ToolError, match="primary role"):
        await send(category="final_review")


@host
@run
async def test_project_local_request_without_target_chat(e):
    from worker import trees

    args = files(e)
    a, b = Fake("codex"), Fake("kimi")
    configure(e, a, b)
    client = build(e)
    job = {
        **args,
        "paths": ["src/item.py"],
        "expected_revision": trees.head(e.cwd),
        "category": "source_analysis",
        "provider": "auto",
        "request_id": "d" * 32,
    }

    async def dispatch(**changes):
        return (await client.call_tool("project_delegate", job | changes))[1]

    with pytest.raises(ToolError, match="unknown chat"):
        await dispatch(chat_ref="chat-0123456789ab")
    with pytest.raises(ToolError):
        await dispatch(paths=["../other/src/item.py"])
    first = await dispatch()
    i = first["task_id"]
    await e.live[i]
    assert (
        first["project"] == "demo"
        and first["base_revision"] == job["expected_revision"]
    )
    assert not center.view(e.task(i)).get("origin_turn")
    assert (await dispatch())["task_id"] == i
    with pytest.raises(ToolError, match="request id conflict"):
        await dispatch(task="Different scope")
    assert len(a.calls) + len(b.calls) == 1
