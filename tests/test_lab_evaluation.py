"""Non-production fixtures. The isolation path runs the actual host score driver."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import lab_api, lab_metrics, lab_workloads, runtime, trees
from worker import lab_evaluation as ev
from worker import lab_factory as factory
from worker import lab_plugins as sdk
from worker import lab_rank_driver as driver
from worker import lab_registry as reg

from .test_lab_metrics import payload
from .test_lab_plugins import integrate
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

SPEC = {
    "schema_version": 2,
    "api_version": 1,
    "name": "test-ranking",
    "project": "demo",
    "version": 1,
    "kind": "evaluation",
    "backend": "paired-ranking-v1",
    "agent": "codex",
    "category": "routine_implementation",
    "rationale": "Compare independently judged retrieval rankings",
    "cutoffs": [1, 5, 10],
    "permissions": ["ranking.evaluate"],
}


def sample(e):
    data = payload()
    data["revision"] = trees.head(e.cwd)
    data["cases"][0]["id"] = "PrivateQuery"
    return reg.encode({"project": "demo", "evaluation": data})


async def stage(e, v=1):
    name = SPEC["name"]
    key = await integrate(e, SPEC | {"version": v})
    row = factory.stage(e, "demo", key, name)
    return (e, "demo", name, v), row["digest"]


who = ("codex", SPEC["category"])


@host
@run
async def test_real_isolated_evaluator_and_rollback(e):
    e.register(e.cwd, "demo")
    args, digest = await stage(e)
    raw = sample(e)
    with pytest.raises(ValueError):
        factory.decide(*args, digest, "activate")
    with pytest.raises(ValueError):
        factory.use(*args, *who, shadow=True)
    with pytest.raises(ValueError):
        await ev.run(*args, *who, raw)
    from worker.git_safe import Git

    git = Git.git

    def unlocked(self, *params, **kwargs):
        assert not e.db.in_transaction
        return git(self, *params, **kwargs)

    with (
        patch.object(Git, "git", unlocked),
        patch.object(runtime, "run", wraps=runtime.run) as invoke,
    ):
        trial = await ev.run(
            *args,
            *who,
            raw,
            shadow=True,
            reload_policy=lambda: e.cfg.model_copy(deep=True),
        )
        cfg, argv, stdin, bound, timeout = invoke.await_args.args
    assert "--unshare-all" in argv and "/usr/bin/bash" not in argv
    assert "/usr/bin/python3" in argv and str(e.cwd) not in str(argv)
    assert b"PrivateQuery" not in stdin and b"revision" not in stdin
    assert bound <= 8192 and timeout <= 10 and cfg.resource_limits.memory_mb <= 256
    assert trial["shadow"] and trial["elapsed_ns"] > 0
    data = ev.Request.model_validate_json(raw).evaluation
    assert "PrivateQuery" not in json.dumps(trial)
    for result in trial["result"]["results"]:
        expected = lab_metrics.evaluate(data, result["k"])
        assert result["paired_delta"] == expected["paired_delta"]
        for side in ("baseline", "candidate"):
            for key, value in result[side].items():
                assert value == expected[side][key]
    assert trial["evaluation_digest"] == expected["evaluation_digest"]
    factory.decide(*args, digest, "activate")
    active = await ev.run(*args, *who, raw)
    assert active["result"] == trial["result"] and not active["shadow"]
    row = lab_api.view(e, "demo")["extensions"][0]
    assert (row["calls"], row["shadow_calls"], row["cases_scored"]) == (2, 1, 4)
    assert "PrivateQuery" not in json.dumps(row)
    next_args, next_digest = await stage(e, 2)
    raw = sample(e)
    await ev.run(*next_args, *who, raw, shadow=True)
    factory.decide(*next_args, next_digest, "activate")
    with pytest.raises(ValueError):
        await ev.run(*args, *who, raw)
    factory.decide(*next_args, next_digest, "rollback")
    assert (await ev.run(*args, *who, raw))["version"] == 1
    factory.decide(*args, digest, "disable")
    with pytest.raises(ValueError):
        await ev.run(*args, *who, raw)
    assert not lab_workloads.occupied(e)


def test_contract_and_privacy():
    example = Path(__file__).resolve().parents[1] / "docs/examples/test-ranking.json"
    assert factory.parse(example.read_bytes()).model_dump() == SPEC
    for changes in (
        {"backend": "custom"},
        {"api_version": True},
        {"permissions": []},
        {"permissions": ["evaluation.read"]},
        {"permissions": ["ranking.evaluate", "ranking.evaluate"]},
        {"cutoffs": [2, 1]},
        {"cutoffs": [1, 1]},
        {"cutoffs": [True]},
        {"cutoffs": [1, 2, 3, 4]},
        {"cutoffs": [201]},
        {"command": "extra"},
    ):
        with pytest.raises(ValueError):
            factory.parse(reg.encode(SPEC | changes))
    data = lab_metrics.Evaluation.model_validate(payload())
    cuts = SPEC["cutoffs"]
    packed = ev.pack(data, cuts)
    response = driver.compute(packed)
    assert ev.validate(reg.encode(response), packed, data, cuts)["cases"] == 2
    with pytest.raises(ValueError):
        ev.validate(reg.encode(response), ev.pack(data, cuts), data, cuts)
    for patching in (
        {"request": "0" * 64},
        {"cases": 3},
        {"api": True},
        {"message": "no raw output"},
        {"results": []},
        {"results": response["results"][::-1]},
    ):
        with pytest.raises(ValueError):
            ev.validate(reg.encode(response | patching), packed, data, cuts)
    for field in (
        "duplicate_positions",
        "judged_positions",
        "returned_positions",
        "raw",
        "map_at_k",
    ):
        wrong = driver.compute(packed)
        wrong["results"][0]["baseline"][field] = 99
        with pytest.raises(ValueError):
            ev.validate(reg.encode(wrong), packed, data, cuts)
    for field in ("mean", "tie"):
        wrong = driver.compute(packed)
        wrong["results"][0]["paired_delta"]["mrr"][field] = (
            0.1 if field == "mean" else 7
        )
        with pytest.raises(ValueError):
            ev.validate(reg.encode(wrong), packed, data, cuts)
    for raw in (b'{"api":1,' + reg.encode(response)[1:], b" " * 8193, b"{}"):
        with pytest.raises(ValueError):
            ev.validate(raw, packed, data, cuts)


@host
@run
async def test_invalid_input_pause_gaming_and_failure_do_not_grant_shadow(e):
    e.register(e.cwd, "demo")
    args, digest = await stage(e)
    raw = sample(e)
    other = json.loads(raw)
    other["evaluation"]["provenance"]["consent"] = False
    inputs = [
        reg.encode(other),
        reg.encode(json.loads(raw) | {"project": "other"}),
        raw.replace(trees.head(e.cwd).encode(), b"1" * 40),
        b'{"project":"demo",' + raw[1:],
        b" " * (ev.MAX_INPUT + 1),
    ]
    with patch.object(runtime, "run") as invoke:
        for bad in inputs:
            with pytest.raises(ValueError):
                await ev.run(*args, *who, bad, shadow=True)
        for override in (("kimi", who[1]), ("codex", "testing")):
            with pytest.raises(ValueError):
                await ev.run(*args, *override, raw, shadow=True)
        with (
            patch.object(e, "options", return_value=e.options() | {"paused": True}),
            pytest.raises(ValueError),
        ):
            await ev.run(*args, *who, raw, shadow=True)
        with pytest.raises(ValueError):
            await ev.run(*args, *who, raw, shadow=True, reload_policy=lambda: None)
        token = lab_workloads.reserve(e, "GAMING")
        try:
            with pytest.raises(lab_workloads.Busy):
                await ev.run(*args, *who, raw, shadow=True)
        finally:
            lab_workloads.unreserve(e, token)
        path = e.root.parent / "other-driver.py"
        path.write_bytes(sdk.DRIVER.read_bytes() + b"\n")
        with patch.object(sdk, "DRIVER", path), pytest.raises(ValueError):
            await ev.run(*args, *who, raw, shadow=True)
        invoke.assert_not_awaited()
    for failure in (
        runtime.Failure("output_limit"),
        TimeoutError(),
        asyncio.CancelledError(),
        (1, b"{}", b""),
        (0, b"{}", b"diagnostic"),
        (0, b"{}", b""),
    ):
        with (
            patch.object(runtime, "run", side_effect=[failure]),
            pytest.raises((ValueError, TimeoutError, asyncio.CancelledError)),
        ):
            await ev.run(*args, *who, raw, shadow=True)
        assert not lab_workloads.occupied(e)
    release = lab_workloads.release

    def failed_release(engine, token):
        release(engine, token)
        raise ValueError("cleanup failed")

    with (
        patch.object(lab_workloads, "release", failed_release),
        pytest.raises(ValueError, match="cleanup failed"),
    ):
        await ev.run(*args, *who, raw, shadow=True)
    with pytest.raises(ValueError):
        factory.decide(*args, digest, "activate")
    assert lab_api.view(e, "demo")["extensions"][0]["calls"] == 0


@host
@run
async def test_concurrent_upgrade_rollback_and_head_change_discard_result(e):
    from worker.engine import Engine

    e.register(e.cwd, "demo")
    args, digest = await stage(e)
    await ev.run(*args, *who, sample(e), shadow=True)
    factory.decide(*args, digest, "activate")
    next_args, next_digest = await stage(e, 2)
    raw = sample(e)
    await ev.run(*next_args, *who, raw, shadow=True)
    other = Engine(e.cfg, e.cwd)

    async def race(cfg, argv, stdin, bound, timeout):
        assert not e.db.in_transaction and lab_workloads.occupied(other)
        for action in ("activate", "rollback"):
            factory.decide(other, *next_args[1:], next_digest, action)
        return 0, reg.encode(driver.compute(stdin)), b""

    async def move(cfg, argv, stdin, bound, timeout):
        trees.git(
            e.cwd,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@localhost",
            "commit",
            "-qm",
            "new fixture",
            "--allow-empty",
        )
        return 0, reg.encode(driver.compute(stdin)), b""

    try:
        for fn, why in ((race, "scope changed"), (move, "revision changed")):
            with patch.object(runtime, "run", fn), pytest.raises(ValueError, match=why):
                await ev.run(*args, *who, raw)
            assert not lab_workloads.occupied(e)
            assert (
                reg.fetch(
                    other, reg.scope(other, "demo"), "extension", SPEC["name"], 1
                )["calls"]
                == 1
            )
    finally:
        other.db.close()


@host
@run
async def test_isolated_owner_cli_ignores_project_imports(e):
    import sys

    from worker.policy import ROOT

    e.register(e.cwd, "demo")
    args, digest = await stage(e)
    home = e.root.parent / "operator"
    cfg = home / ".config/kimi-worker/config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        (ROOT / "config.example.toml")
        .read_text()
        .replace("~/.local/state/kimi-worker", str(e.root))
        .replace("~/.local/share/kimi-worker-demo", str(e.cwd))
        .replace("task_timeout = 900", "task_timeout = 18")
    )
    (e.cwd / "worker.py").write_text("raise RuntimeError('untrusted')")

    async def cli(*command, data=b"", status=0):
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            str(ROOT / "entry.py"),
            *command,
            cwd=e.cwd,
            env={
                "HOME": str(home),
                "PATH": "/usr/bin",
                "PYTHONPATH": str(e.cwd),
                "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}",
            },
            stdin=-1,
            stdout=-1,
            stderr=-1,
        )
        out, err = await proc.communicate(data)
        assert proc.returncode == status
        assert b"PrivateQuery" not in err + out
        if status:
            assert not out and b"Traceback" not in err
            return None
        return json.loads(out)

    schema = await cli("plugin-sdk", "schema", "--kind", "evaluation")
    assert schema["additionalProperties"] is False
    report = await cli("plugin-sdk", "validate", data=reg.encode(SPEC))
    assert report["digest"] == digest
    options = (
        SPEC["name"],
        "--agent",
        who[0],
        "--category",
        who[1],
        "--version",
        "1",
        "--evaluation",
    )
    raw = sample(e)
    for extra in [("--numeric",), ()]:
        await cli(
            "extension",
            "demo",
            "shadow",
            *options,
            *extra,
            data=b'{"PrivateQuery":1}',
            status=2,
        )
    result = await cli("extension", "demo", "shadow", *options, data=raw)
    assert result["shadow"] and result["contract"] == report["contract"]
    assert result["result"]["cases"] == 2
    factory.decide(*args, digest, "activate")
    result = await cli("extension", "demo", "use", *options, data=raw)
    assert not result["shadow"] and result["revision"] == trees.head(e.cwd)
