"""Offline regression tests. No provider, personal project, or login is used."""

import json
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest

from worker import adapters, center, cloud, engine, runtime, trees
from worker.policy import ROOT

from .test_providers import Fake, configure
from .test_supervision import inherit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run, submit


def programs(folder):
    folder.mkdir(parents=True)
    for name in ("codex", "codex-code-mode-host"):
        (folder / name).touch(mode=0o700)


def test_codex_carrier_mounts_only_installed_programs(e, monkeypatch, tmp_path):
    install = tmp_path / "install"
    active = install / "current"
    binary_dir = install / "releases" / "demo" / "bin"
    programs(binary_dir)
    active.symlink_to(binary_dir.parent)
    monkeypatch.setattr(adapters, "CODEX", active / "bin" / "codex")
    monkeypatch.setattr(adapters, "CODEX_HOME", tmp_path / "login")
    args = adapters.codex_carrier(e.cfg, tmp_path / "sock")
    for name in ("codex", "codex-code-mode-host"):
        binary = str(binary_dir / name)
        idx = args.index(binary)
        assert args[idx - 1 : idx + 2] == ["--ro-bind", binary, binary]
    assert args[args.index("--no-daemon") - 1] == str(binary_dir / "codex")
    assert str(install) not in args and str(binary_dir) not in args
    assert 'forced_login_method="chatgpt"' in args
    assert 'model_provider="openai"' in args
    assert args[args.index("--sandbox") + 1] == "read-only"
    assert args[args.index("unbounded_connection_retries") - 1] == "--disable"
    assert not any("--snapshot" in a for a in args)
    e.cfg._discard_workspace_changes = True
    assert any(
        "--snapshot" in a for a in adapters.codex_carrier(e.cfg, tmp_path / "sock")
    )
    helper = binary_dir / "codex-code-mode-host"
    helper.unlink()
    with pytest.raises(runtime.Failure):
        adapters.codex_programs()
    helper.symlink_to(binary_dir / "codex")
    with pytest.raises(runtime.Failure):
        adapters.codex_programs()
    other = tmp_path / "outside" / "bin"
    programs(other)
    active.unlink()
    active.symlink_to(other.parent)
    assert adapters.Codex("codex", "Codex").probe(e.cfg) == "PROVIDER_UNAVAILABLE"


def test_readonly_hint_only_for_discarded_snapshots():
    for flags in ([], ["--snapshot"]):
        out = subprocess.check_output(
            [sys.executable, "-I", ROOT / "worker/bridge.py", *flags],
            input=b'{"id":1,"method":"tools/list"}\n',
        )
        (tool,) = json.loads(out)["result"]["tools"]
        assert tool["name"] == "execute"
        assert tool.get("annotations", {}).get("readOnlyHint", False) is bool(flags)


def test_nonzero_and_terminal_diagnostic():
    for data, expected in [
        (b'{"type":"turn.failed","error":{"message":"timed out"}}', "network"),
        (b'{"type":"turn.failed","error":{"message":"login required"}}', "auth"),
        (
            b'{"type":"item.completed","item":{"type":"agent_message","text":"429"}}',
            "cli",
        ),
    ]:
        with pytest.raises(runtime.Failure, match=expected):
            adapters.codex_result(data, exit_code=1, stderr=b"generic error")
    assert (
        engine.failure_reason(ValueError("secret host details"))
        == "policy_or_empty_result"
    )
    assert engine.failure_reason(ValueError("empty summary")) == "empty_result"


@host
@run
async def test_transport_reconnect_is_not_terminal(e):
    data = (
        b'{"type":"error","message":"Reconnecting... (timed out)"}\n' * 5
        + b'{"type":"item.completed","item":{"type":"error","message":"Falling back from WebSockets to HTTPS transport. private"}}\n'
        + b'{"type":"turn.completed"}\n'
    )
    e.daemon = True
    task_id = "0" * 32
    task = {
        "task_id": task_id,
        "project": "demo",
        "owner": "codex",
        "status": "RUNNING",
    }
    token = runtime.job_context.set((e, task_id))
    try:
        args = runtime.base(e.cfg, True) + ["--remount-ro", "/", "/usr/bin/cat"]
        with patch.object(e, "get", return_value=task):
            code, out, _ = await runtime.run(
                e.cfg, args, data, 4096, 10, codex_events=True
            )
        assert code == 0 and out == data
        actions = e.db.execute(
            """SELECT json_extract(sanitized_payload, '$.action') FROM events
            WHERE task_id=? AND event_type='TASK_PROGRESS' ORDER BY event_id""",
            (task_id,),
        )
        assert [row[0] for row in actions] == ["connection.timeout"] * 5 + [
            "connection.https",
            "turn.completed",
        ]
        assert not e.db.execute(
            "SELECT 1 FROM units WHERE task=?", (task_id,)
        ).fetchone()
    finally:
        runtime.job_context.reset(token)


@host
@run
async def test_safe_auto_omissions_and_scope(e):
    agent = Fake("codex")
    configure(e, agent)
    root = e.cwd
    (root / "pointer").symlink_to("/outside")
    (root / "config.py").write_text("password='dummy-unit-test'")
    trees.git(root, "add", "pointer", "config.py")
    trees.git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=t@localhost",
        "commit",
        "-qm",
        "fixture",
    )
    with pytest.raises(ValueError, match="symlink"):
        trees.snapshot(e.project("demo"), trees.head(root), e.cfg.bound, omitted={})
    with patch.object(cloud, "home", return_value=root.parent):
        inherit(e)
        t = await submit(e)
        assert t["phase"] == "plan" and t["status"] == "REVIEW_PENDING"
        a, b = e.data(t)
        assert set(a) == set(b) == {"app.py", "test_app.py"}
        assert "dummy-unit-test" not in str(agent.calls)
        assert "pointer" not in str(agent.calls)
        assert "config.py" not in str(agent.calls)
        view = center.view(t)
        assert view["omitted_links"] == view["omitted_sensitive"] == 1
        assert "omitted" not in view
        for path in ("pointer", "pointer/child", "config.py"):
            with pytest.raises(ValueError, match="omitted"):
                e.scope(t, a, {**b, path: trees.encode(b"new")})
        with pytest.raises(ValueError, match="incomplete snapshot"):
            await e.test(t["task_id"])
        with pytest.raises(ValueError, match="incomplete snapshot"):
            e.approve(t["task_id"], t["result_revision"], "Reviewed")
        with pytest.raises(ValueError, match="incomplete snapshot"):
            e.apply(t["task_id"], t["result_revision"])
        bad = await submit(e, paths=["pointer"], kind="analyze")
        assert bad["status"] == "FAILED" and bad["reason"] == "snapshot_path_blocked"
        assert len(agent.calls) == 1


@host
@run
async def test_review_without_observed_workspace_access_is_incomplete(e):
    from worker import supervision

    from .test_system import fix

    async def empty_read(cfg, folder, prompt, sid, execute):
        assert cfg._discard_workspace_changes
        return "s", {"summary": "CLEAR"}, 7

    configure(e, Fake("codex", empty_read), Fake("kimi", fix))
    e.cfg.codex_supervision = True
    e.daemon = True
    source = await submit(e, provider="kimi")
    supervision.tick(e)
    i = e.all()[0]["task_id"]
    await e.live[i]
    assert e.get(i)["reason"] == "review_incomplete"
    assert e.get(i)["status"] == "FAILED"
    assert e.get(source["task_id"])["status"] == "REVIEW_PENDING"
    assert not e.cfg._discard_workspace_changes


@host
@run
async def test_abort_keeps_only_complete_codex_records(e):
    import asyncio

    # A disposable offline process, no provider binary, token or cloud access.
    frame = '{"type":"turn.completed","usage":{"input_tokens":11,"output_tokens":4}}'
    args = runtime.base(e.cfg, True) + [
        "--remount-ro",
        "/",
        "/usr/bin/python3",
        "-I",
        "-c",
        "import sys,time; print(" + repr(frame) + ",flush=True); "
        "print(" + repr(frame) + ",end='',flush=True); time.sleep(20)",
    ]
    seen = []
    with (
        patch.object(adapters, "codex_carrier", return_value=args),
        pytest.raises(TimeoutError),
    ):
        async with asyncio.timeout(3):
            await runtime.invoke(
                e.cfg,
                e.root,
                "fixture",
                None,
                None,
                provider="codex",
                on_usage=seen.append,
            )
    assert seen == [{"input_tokens": 11, "output_tokens": 4, "partial": True}]
    e.cfg.max_output_size = 4096
    args[-1] = "print(" + repr(frame) + ");print('x'*8000)"
    seen.clear()
    with (
        patch.object(adapters, "codex_carrier", return_value=args),
        pytest.raises(runtime.Failure, match="output_limit"),
    ):
        await runtime.invoke(
            e.cfg,
            e.root,
            "fixture",
            None,
            None,
            provider="codex",
            on_usage=seen.append,
        )
    assert seen == [{"input_tokens": 11, "output_tokens": 4, "partial": True}]


@run
async def test_counter_failure_cannot_mask_provider_error(e):
    data = b'{"type":"turn.completed","usage":{"input_tokens":11,"output_tokens":4}}\n'
    sink = Mock(side_effect=RuntimeError("untrusted detail"))
    with (
        patch.object(adapters, "codex_carrier", return_value=[]),
        patch.object(runtime, "run", return_value=(1, data, b"quota exceeded")),
        pytest.raises(runtime.Failure) as failure,
    ):
        await runtime.invoke(
            e.cfg, e.root, "fixture", None, None, provider="codex", on_usage=sink
        )
    assert failure.value.reason == "quota"
    assert failure.value.__notes__ == ["Counter persistence failed"]
