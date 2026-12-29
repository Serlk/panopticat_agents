"""Reviewed metric cards on an isolated project, with actual worker gate checks."""

import json
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from worker import lab_api, lab_backup, runtime
from worker import lab_factory as factory
from worker import lab_plugins as sdk
from worker import lab_registry as reg
from worker.engine import Engine

from .test_system import e as e  # noqa: PLC0414
from .test_system import host, pages, run, submit

SPEC = {
    "schema_version": 2,
    "api_version": 1,
    "name": "test-cost",
    "project": "demo",
    "version": 1,
    "kind": "dashboard",
    "agent": "codex",
    "category": "routine_implementation",
    "rationale": "Group measured attempts with outcomes",
    "capabilities": [
        "attempts",
        "known_tokens",
        "measured_attempts",
        "accepted",
        "outcome_samples",
        "tests_passed",
    ],
    "permissions": ["attempts.read", "evaluation.read"],
}


def parse(**changes):
    return factory.parse(reg.encode(SPEC | changes))


def test_closed_contract_and_offline_cli():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "docs/examples/test-cost.json"
    assert factory.parse(example.read_bytes()) == parse()
    spec = parse()
    digest = sdk.negotiate(spec, sdk.GRANTS)
    assert len(digest) == 64
    with pytest.raises(ValueError):
        sdk.negotiate(spec, {"attempts.read"})
    with pytest.raises(ValueError):
        sdk.registry([sdk.PORTS[0]] * 2)
    for invalid in [
        {"api_version": True},
        {"schema_version": True},
        {"api_version": 2},
        {"schema_version": 1},
        {"capabilities": []},
        {"capabilities": ["tasks", "tasks"], "permissions": ["tasks.read"]},
        {"capabilities": ["__dict__"]},
        {"permissions": ["attempts.read"]},
        {"permissions": SPEC["permissions"] + ["machine.read"]},
        {"tools": ["curl"]},
        {"command": "echo 1"},
        {"url": "file:///tmp/not-allowed"},
        {"html": "<b>unsafe</b>"},
        {"permissions": ["attempts.read", "shell.exec"]},
        {"kind": "runtime"},
        {"name": "../foo"},
        {"category": "root"},
        {"agent": "human"},
        {"project": "../demo"},
    ]:
        with pytest.raises(ValueError):
            parse(**invalid)
    with pytest.raises(ValueError):
        factory.parse(b'{"kind":"skill",' + reg.encode(SPEC)[1:])
    for action in ("schema", "catalog", "validate"):
        p = subprocess.run(
            [sys.executable, "-m", "worker.lab_plugins", action],
            input=reg.encode(SPEC),
            check=True,
            capture_output=True,
            timeout=10,
        )
        value = json.loads(p.stdout)
        if action == "validate":
            assert value == {
                "status": "COMPATIBLE",
                "contract": digest,
                "digest": reg.sha(reg.encode(SPEC)),
            }
        if action == "catalog":
            assert len(value["ports"]) == 10
        if action == "schema":
            assert value["additionalProperties"] is False


def test_port_contracts_and_missing_telemetry(e):
    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    for port in sdk.PORTS:
        spec = parse(capabilities=list(port.keys), permissions=[port.permission])
        result = sdk.preview(e, "demo", ns, spec)
        assert [x["key"] for x in result] == list(port.keys)
        assert all(x["source"] == port.kind for x in result)
    assert sdk.render(parse(), {}, [])[1]["value"] is None
    metric = dict.fromkeys(SPEC["capabilities"], 1) | {"fully_measured_attempts": 1}
    rows = [
        metric | {"provider": "codex", "category": "testing"},
        metric | {"provider": "kimi", "category": "routine_implementation"},
        metric | {"provider": "codex", "category": "routine_implementation"},
    ]
    assert sdk.render(parse(), {}, rows)[0]["value"] == 1
    rows[-1]["known_tokens"] = 2**53
    with pytest.raises(ValueError):
        sdk.render(parse(), {}, rows)


async def integrate(e, spec):
    import base64

    path = {
        "test-cost": "test-cost.json",
        "test-ranking": "test-ranking.json",
        "summary": "summary.json",
        "review-list": "review-list.json",
    }[spec["name"]]
    payload = base64.b64encode(reg.encode(spec)).decode()

    async def implement(cfg, folder, prompt, sid, execute):
        result = await execute(
            f"mkdir -p panopticat/extensions && printf '%s' '{payload}' | base64 -d > panopticat/extensions/{path} && sed -i 's/a-b/a+b/' app.py"
        )
        assert result["code"] == 0
        return "a1", {"summary": "test-only extension recipe"}, 10

    with patch.object(runtime, "invoke", implement):
        t = await submit(e)
    key = t["task_id"]
    assert t["status"] == "REVIEW_PENDING"
    with pytest.raises(ValueError):
        factory.stage(e, "demo", key, spec["name"])
    await e.test(key)
    pages(e, key)
    e.approve(
        key,
        t["result_revision"],
        "Independently checked fixture and dashboard contract",
    )
    e.apply(key, t["result_revision"])
    return key


async def publish(e, spec=SPEC):
    key = await integrate(e, spec)
    row = factory.stage(e, "demo", key, spec["name"])
    args = e, "demo", spec["name"], spec["version"]
    before = lab_api.view(e, "demo")
    assert all(c["version"] != row["version"] for c in before["plugins"]["cards"])
    with pytest.raises(ValueError):
        factory.decide(*args, row["digest"], "activate")
    result = factory.use(*args, spec["agent"], spec["category"], shadow=True)
    assert result["shadow"] and result["result"]["metrics"]
    factory.decide(*args, row["digest"], "activate")
    return row


@host
@run
async def test_independent_gate_projection_rollback_and_backup(e):
    e.register(e.cwd, "demo")
    first = await publish(e)
    ns = reg.scope(e, "demo")

    def current():
        return lab_api.view(e, "demo")["plugins"]

    before = reg.fetch(e, ns, "extension", SPEC["name"], 1)
    data = current()
    assert data["cards"][0]["id"] == SPEC["name"]
    assert data["cards"][0]["version"] == 1
    assert SPEC["rationale"] not in json.dumps(data)
    assert (
        current() == data and reg.fetch(e, ns, "extension", SPEC["name"], 1) == before
    )
    second = await publish(
        e,
        SPEC
        | {
            "version": 2,
            "permissions": ["profile.read"],
            "capabilities": ["profile_version"],
        },
    )
    assert current()["cards"][0]["version"] == 2
    factory.decide(e, "demo", SPEC["name"], 2, second["digest"], "rollback")
    assert current()["cards"][0]["version"] == 1
    other = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")}),
        e.cwd,
    )
    try:
        e.db.backup(other.db)
        assert lab_backup.verify(e, other.root) == 2
        lab_backup.restrict_restored(e, other)
        assert not lab_api.view(other, "demo")["plugins"]["cards"]
    finally:
        other.db.close()
    e.cfg.allowed_projects["demo"].exclude.append("private")
    assert current()["blocked"] == 1 and not current()["cards"]
    e.cfg.allowed_projects["demo"].exclude.pop()
    assert current()["cards"]
    blob = reg.path_for(e.root, ns, first["digest"])
    blob.write_bytes(b"{}")
    assert current()["blocked"] == 1 and not current()["cards"]
    factory.decide(e, "demo", SPEC["name"], 1, first["digest"], "disable")
    assert current()["blocked"] == 0 and not current()["cards"]


@host
@run
async def test_replaced_git_and_revoked_integration(e):
    e.register(e.cwd, "demo")
    row = await publish(e)
    (e.cwd / ".git").rename(e.cwd.parent / "old-git")
    shutil.copytree(e.cwd.parent / "old-git", e.cwd / ".git")
    with pytest.raises(ValueError, match="repository changed"):
        factory.stage(e, "demo", row["task"], SPEC["name"])
    assert not lab_api.view(e, "demo")["plugins"]["cards"]
    (e.cwd / ".git").rename(e.cwd.parent / "new-git")
    (e.cwd.parent / "old-git").rename(e.cwd / ".git")
    e.apply(row["task"], row["result"], rollback=True)
    info = lab_api.view(e, "demo")["plugins"]
    assert info["blocked"] == 1 and not info["cards"]


def test_provider_task_counts_across_model_switch_and_partial_usage(e):
    from .test_lab_metrics import put, task

    t = task(e, 2)
    previous = t["attempts"][0]
    t["attempts"].append(
        previous | {"model": "new", "transport_usage": {"input_tokens": 7}}
    )
    put(e, t)
    spec = parse(
        capabilities=["tasks", "attempts", "known_tokens"],
        permissions=["tasks.read", "attempts.read"],
    )
    values = sdk.preview(e, "demo", reg.scope(e, "demo"), spec)
    assert [r["value"] for r in values] == [1, 2, None]


@host
@run
async def test_card_project_isolation_and_rejected_manifest(e):
    e.register(e.cwd, "demo")
    other = e.cwd.parent / "sibling"
    shutil.copytree(e.cwd, other)
    e.cfg.allowed_projects["sibling"] = e.cfg.allowed_projects["demo"].model_copy(
        update={"path": str(other)}
    )
    e.register(other, "sibling")
    await publish(e)
    e.daemon = True
    with pytest.raises(ValueError, match="wrong project"):
        sdk.preview(e, "sibling", reg.scope(e, "sibling"), parse())
    with pytest.raises(ValueError, match="wrong project"):
        sdk.cards(e, "sibling", reg.scope(e, "demo"), [], {})
    assert lab_api.view(e, "demo")["plugins"]["cards"]
    assert lab_api.view(e, "sibling")["plugins"]["cards"] == []
    with pytest.raises(ValueError):
        factory.use(e, "sibling", SPEC["name"], 1, SPEC["agent"], SPEC["category"])
