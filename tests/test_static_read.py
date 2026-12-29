"""No model calls. All project data, accounts and workers are disposable fixtures."""

import asyncio
import hashlib
import json
import subprocess
import sys
from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from worker import runtime, trees
from worker.engine import Job
from worker.policy import ROOT
from worker.server import build

from .test_file_view import commit
from .test_profiles import put
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def setup(e):
    def skill(scope, name):
        d = e.root / "profile-skills/projects/demo" / scope / name
        d.mkdir(mode=0o700, parents=True)
        path = d / "SKILL.md"
        path.write_text(
            f"---\nname: {name}\ndescription: read fixture\n---\nUse units for {name}."
        )
        path.chmod(0o600)
        return path

    paths = {
        name: skill(scope, name)
        for scope, name in [
            ("shared", "geometry"),
            ("shared", "verify"),
            ("shared", "physics"),
            ("codex", "client-only"),
            ("kimi", "worker-only"),
        ]
    }
    put(
        e,
        kind="godot_game",
        text='[skills]\nshared=["geometry","physics","verify"]\ncodex=["client-only"]\nkimi=["worker-only"]\n[routing.testing]\nrequired_skills=["verify"]',
    )
    return paths


def request(e, **kw):
    return {
        "kind": "analyze",
        "task": "Read the two inputs",
        "criteria": ["Report evidence"],
        "paths": ["app.py", "test_app.py"],
        "category": "testing",
        "role": "qa_engineer",
        "required_skills": ["geometry"],
        "static_read": True,
        "mode": "SAFE",
        "expected_revision": trees.head(e.cwd),
    } | kw


async def delegate(e, **kw):
    i = (await build(e).call_tool("project_delegate", request(e, **kw)))[1]["task_id"]
    await e.live[i]
    return e.task(i)


async def inspect(cfg, folder, prompt, sid, execute):
    assert cfg._static_read and "workspace.execute" not in prompt
    assert "worker-only" not in prompt
    for name in ["geometry", "verify"]:
        reply = await execute({"tool": "read_skill", "name": name})
        assert ("Use units for " + name) in reply["text"]
    for path in ["app.py", "test_app.py"]:
        reply = await execute({"tool": "read_file", "path": path})
        assert reply["next_offset"] is None and reply["revision"] in prompt
        assert "add(" in reply["text"]
    return None, {"summary": "inspected"}, 32


@run
async def test_static_codex_under_pause(e):
    setup(e)

    async def work(cfg, folder, prompt, sid, execute):
        for req in [
            "pwd",
            {"command": "pwd"},
            {"tool": "read_file", "path": "app.py", "command": "pwd"},
            {"tool": "read_skill", "name": "kimi-reviewer"},
            {"tool": "read_skill", "name": "worker-only"},
            {"tool": "read_file", "path": "../app.py"},
            {"tool": "read_file", "path": "app.py", "offset": True},
            {"tool": "read_file", "path": "app.py", "offset": 43},
            {"tool": "read_file", "path": "other"},
        ]:
            with pytest.raises(ValueError):
                await execute(req)
        return await inspect(cfg, folder, prompt, sid, execute)

    kimi = Fake("kimi")
    configure(e, Fake("codex", work), kimi)
    e.db.execute("UPDATE options SET config=json_set(config,'$.pause_kimi',1)")
    with patch.object(runtime, "offline", side_effect=AssertionError):
        t = await delegate(e)
    assert t["status"] == "COMPLETED" and t["owner"] == "codex" and not kimi.calls, (
        t.get("reason")
    )
    assert t["profile"]["role"] == t["role"] == "qa_engineer" and t["mode"] == "SAFE"
    assert (
        t["result_revision"] == t["base_hash"]
        and t["expected_revision"] == t["base_revision"]
    )
    m = build(e)
    result = (await m.call_tool("kimi_status", {"task_id": t["task_id"]}))[1][
        "inspection"
    ]
    assert (
        sorted(result["skills_read"])
        == sorted(result["selected"])
        == ["geometry", "verify"]
    )
    assert (
        result["files_read"]["app.py"]
        == hashlib.sha256((e.cwd / "app.py").read_bytes()).hexdigest()
    )
    assert len(result["files_read"]) == 2 and not t.get("artifact_count")
    assert "Use units" not in str(e.events())
    resolve = (
        await m.call_tool(
            "project_skills",
            {
                "action": "resolve",
                "agent": "codex",
                "category": "testing",
                "required_skills": ["geometry"],
            },
        )
    )[1]
    assert set(resolve["skills"]) == {"geometry", "verify"}
    assert e.report(t)["inspection_history"][0]["inspection"] == result


@run
async def test_failover_no_inherited_reads(e):
    setup(e)

    async def quota(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_file", "path": "app.py"})
        await execute({"tool": "read_skill", "name": "verify"})
        raise runtime.Failure("quota")

    configure(e, Fake("codex", inspect), Fake("kimi", quota))
    t = await delegate(e, provider="kimi")
    assert t["status"] == "COMPLETED" and t["owner"] == "codex", t["reason"]
    first, second = t["attempts"]
    assert first["end"] <= second["at"]
    assert (
        "task-report" in first["inspection"]["selected"]
        and "task-report" not in second["inspection"]["selected"]
    )
    assert (
        len(first["inspection"]["files_read"]) == 1
        and len(second["inspection"]["files_read"]) == 2
    )
    assert "task-report" not in e.providers.adapters["codex"].calls[0][0]


@run
async def test_static_reject_claims_and_bad_inputs(e):
    setup(e)
    c = Fake("codex")
    configure(e, c)
    for change in [
        {"expected_revision": "0" * 40},
        {"expected_revision": None},
        {"kind": "task"},
        {"paths": ["."]},
        {"paths": ["../app.py"]},
        {"role": "integration_authority"},
        {"mode": "AGGRESSIVE"},
    ]:
        with pytest.raises(ToolError):
            await delegate(e, **change)
    assert not c.calls and not e.all()
    t = await delegate(e, paths=["app.py", "absent.py"])
    assert t["reason"] == "static_scope_mismatch" and not c.calls
    t = await delegate(e)
    assert t["status"] == "FAILED" and t["reason"] == "incomplete_static_read"
    assert not t["attempts"][-1]["inspection"]["files_read"]
    with pytest.raises(ValueError):
        e.submit(Job(project="demo", **request(e)))


@run
async def test_pin_and_hash_revocation(e):
    paths = setup(e)
    c = Fake("codex")
    configure(e, c)
    with patch.object(e, "start"):
        i = e.submit(Job(project="demo", **request(e)), shared_scope=True)["task_id"]
    paths["geometry"].write_text(paths["geometry"].read_text() + " edited")
    await e.schedule(i)
    assert e.task(i)["reason"] == "profile_changed" and not c.calls
    with patch.object(e, "start"):
        i = e.submit(Job(project="demo", **request(e)), shared_scope=True)["task_id"]
    (e.cwd / "new").write_text("new")
    commit(e.cwd)
    await e.schedule(i)
    assert e.task(i)["reason"] == "base_changed" and not c.calls


@run
async def test_nonstatic_codex_explicit_skill_only(e):
    setup(e)
    c = Fake("codex")
    configure(e, c)
    t = await delegate(
        e,
        static_read=False,
        category="source_analysis",
        required_skills=["client-only"],
    )
    assert t["status"] == "COMPLETED" and "Use units for client-only" in c.calls[0][0]
    assert "worker-only" not in c.calls[0][0]
    assert t["attempts"][0]["inspection"]["skills_read"] == []
    for name in ("worker-only", "kimi-reviewer"):
        t = await delegate(e, required_skills=[name])
        assert t["status"] == "WAITING_FOR_PROVIDER" and t["reason"] == "missing_skill"
    assert len(c.calls) == 1


@run
async def test_static_paging(e):
    setup(e)
    (e.cwd / "multi.txt").write_text("й" * 8192 + "last")
    commit(e.cwd)

    async def work(cfg, folder, prompt, sid, execute):
        msg = {"tool": "read_file", "path": "multi.txt"}
        reply = await execute(msg)
        assert reply["next_offset"] == 8192
        if "full read" in prompt:
            assert (await execute(msg | {"offset": 8192}))["text"] == "last"
        await execute({"tool": "read_skill", "name": "physics"})
        return None, {"summary": "checked"}, 3

    configure(e, Fake("codex", work))
    opts = {
        "category": "source_analysis",
        "required_skills": ["physics"],
        "paths": ["multi.txt"],
        "role": "researcher",
    }
    partial = await delegate(e, **opts)
    assert partial["reason"] == "incomplete_static_read"
    complete = await delegate(e, **opts, task="full read")
    assert complete["status"] == "COMPLETED" and complete["role"] == "researcher"


def test_static_bridge_no_execute():
    result = subprocess.check_output(
        [sys.executable, "-I", ROOT / "worker/bridge.py", "--static"],
        input=b'{"id":1,"method":"tools/list"}\n{"id":2,"method":"tools/call","params":{"name":"execute","arguments":{"command":"pwd"}}}\n',
    )
    listing, refusal = map(json.loads, result.splitlines())
    assert {t["name"] for t in listing["result"]["tools"]} == {
        "read_file",
        "read_skill",
    }
    assert "error" in refusal


@run
async def test_static_socket_blocks_shell(e):
    e.cfg._static_read = True
    calls = []

    async def execute(obj):
        calls.append(obj)
        return {"text": "fixture"}

    async def fake_run(cfg, sock, *args, **kwargs):
        async def send(payload):
            with runtime.bind_address(sock) as address:
                reader, writer = await asyncio.open_unix_connection(address)
            writer.write(json.dumps(payload).encode() + b"\n")
            await writer.drain()
            result = json.loads(await reader.readline())
            writer.close()
            await writer.wait_closed()
            return result

        assert "error" in await send({"command": "pwd"})
        assert (await send({"tool": "read_file", "path": "app.py"}))[
            "text"
        ] == "fixture"
        return 0, b'{"role":"assistant","content":"ready"}\n', b""

    with (
        patch.object(
            runtime, "carrier", side_effect=lambda cfg, folder, sock, sid: sock
        ),
        patch.object(runtime, "run", side_effect=fake_run),
    ):
        await runtime.invoke(e.cfg, e.root, "fixture", None, execute)
    assert calls == [{"tool": "read_file", "path": "app.py"}]


@run
async def test_non_owner_skill_rotation_does_not_decline_codex(e):
    paths = setup(e)
    configure(e, Fake("codex", inspect), Fake("kimi"))
    e.db.execute("UPDATE options SET config=json_set(config,'$.pause_kimi',1)")
    with patch.object(e, "start"):
        i = e.submit(Job(project="demo", **request(e)), shared_scope=True)["task_id"]
    paths["worker-only"].write_text(paths["worker-only"].read_text() + " updated")
    await e.schedule(i)
    assert e.task(i)["owner"] == "codex" and e.task(i)["status"] == "COMPLETED"


@run
async def test_reader_refuses_head_change_and_never_uses_shell(e):
    setup(e)

    async def work(*args):
        reply = await inspect(*args)
        (e.cwd / "new").write_text("new")
        commit(e.cwd)
        return reply

    configure(e, Fake("codex", work))
    t = await delegate(e)
    assert t["status"] == "FAILED" and t["reason"] == "base_changed"


def test_read_only_carriers(e):
    from worker import adapters

    e.cfg._static_read = True
    with patch.object(
        adapters, "codex_programs", return_value=(e.root / "binary", e.root / "helper")
    ):
        codex = adapters.codex_carrier(e.cfg, e.root / "socket")
    assert 'mcp_servers.workspace.args=["-I","/bridge.py","--static"]' in codex
    with (
        patch.object(runtime, "managed", return_value=""),
        patch.object(runtime, "KHOME", e.root / "fake"),
    ):
        kimi = runtime.carrier(e.cfg, e.root, e.root / "sock", "previous")
    assert str(ROOT / "worker/reader.json") in kimi and "--session" not in kimi
    assert kimi[-2:] == ["--agent", "isolated-reader"]
    assert (
        json.loads((ROOT / "worker/reader.json").read_text())["mcpServers"][
            "workspace"
        ]["args"][-1]
        == "--static"
    )
