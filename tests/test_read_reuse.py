"""Disposable repositories, real scheduler and MCP, controlled in-process adapters."""

import json
from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from worker import briefing, read_reuse, supervision, trees
from worker.server import build

from .test_context_delta import chat
from .test_file_view import commit
from .test_providers import Fake, configure
from .test_static_read import setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import run

PART = {
    "paths": ["app.py"],
    "task": "Check the arithmetic",
    "criteria": ["Describe the expression"],
}
OTHER = {
    "paths": ["test_app.py"],
    "task": "Check the assertion",
    "criteria": ["Describe the assertion"],
}


async def inspect(cfg, folder, prompt, sid, execute):
    assert cfg._static_read and "Closed inputs only" in prompt
    fields = json.loads(prompt.split("\n")[1])
    for skill in json.loads(
        prompt.split("Required skills ")[1].split(" Return JSON")[0]
    ):
        await execute({"tool": "read_skill", "name": skill})
    for path in fields["paths"]:
        await execute({"tool": "read_file", "path": path})
    return (
        "fixture",
        {"summary": "USEFUL — " + path + " describes the arithmetic expression."},
        100,
    )


def start(e):
    skills = setup(e)
    configure(e, Fake("kimi", inspect), Fake("codex", inspect))
    e.daemon = e.cfg.codex_supervision = True
    return skills, build(e), chat(e)


async def send(e, m, ref, *parts, **kw):
    return (
        await m.call_tool(
            "project_read_batch",
            {
                "chat_ref": ref,
                "expected_revision": trees.head(e.cwd),
                "parts": list(parts or [PART]),
            }
            | kw,
        )
    )[1]


async def rated(e, m, ref, part=PART):
    i = (await send(e, m, ref, part))["parts"][0]["task_id"]
    await e.live[i]
    t = e.task(i)
    assert (t["owner"], t["status"]) == ("kimi", "COMPLETED"), (
        t["profile"]["reason"],
        t.get("reason"),
    )
    supervision.tick(e)
    a = e.all()[0]
    assert a.get("advisory")
    await e.live[a["task_id"]]
    supervision.tick(e)
    t = e.task(i)
    assert t.get("read_proof"), e.task(a["task_id"]).get("reason")
    return t


@run
async def test_incremental(e):
    _, m, ref = start(e)
    with patch.object(briefing, "augment", side_effect=AssertionError):
        t = await rated(e, m, ref)
        await rated(e, m, ref, OTHER)
    (e.cwd / "test_app.py").write_text("assert 2 == 2\n")
    commit(e.cwd)
    ref = chat(e, turn="next")
    a, b = (await send(e, m, ref, PART, OTHER))["parts"]
    assert a["status"] == "REUSED", a
    assert (
        a["source_task"] == t["task_id"]
        and a["review_task"] == t["codex_rating"]["task"]
    )
    assert a["source_revision"] != a["requested_revision"] == trees.head(e.cwd)
    assert "approval" not in a and "task_id" not in a
    assert "task_id" in b and len(e.all()) == 5
    await e.live[b["task_id"]]
    assert (await send(e, m, ref, PART, OTHER))["parts"][0] == a
    assert (
        e.db.execute(
            "select count(*) from events where event_type='ANALYSIS_REUSED'"
        ).fetchone()[0]
        == 1
    )
    assert len(e.providers.adapters["kimi"].calls) == 3
    assert not briefing.verified(e, "demo", t["base_revision"], "kimi", {"app.py"})


@run
async def test_same_revision_reuse_and_branch(e):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    a = (await send(e, m, chat(e, turn="later")))["parts"][0]
    assert a["status"] == "REUSED" and a["source_revision"] == a["requested_revision"]
    assert t["read_contract"]["scope"] not in json.dumps(a)
    from worker import shadow_policy

    report = shadow_policy.report(e, "demo", [])
    assert [(r["code"], r["count"]) for r in report["findings"]] == [
        ("VERIFIED_READS_REUSED", 1)
    ]
    assert PART["task"] not in json.dumps(report)
    trees.git(e.cwd, "switch", "-qc", "other")
    new = (await send(e, m, chat(e, turn="branch")))["parts"][0]
    assert new["task_id"] != t["task_id"]
    await e.live[new["task_id"]]


@run
async def test_full_dependency_modes_and_skills(e):
    skills, m, ref = start(e)
    part = PART | {"required_skills": ["geometry"], "paths": ["app.py", "test_app.py"]}
    original = await rated(e, m, ref, part)
    rev = original["base_revision"]

    def remaining():
        return read_reuse.prepare(
            e,
            "demo",
            ref,
            rev,
            read_reuse.ReadPart(**part),
            read_reuse.scope(e, "demo", ref, rev),
        )[1]

    contract = remaining()
    assert contract == original["read_contract"]
    skill = skills["geometry"]
    old = skill.read_bytes()
    skill.write_bytes(old + b"\nMore evidence.")
    assert remaining() != contract
    skill.write_bytes(old)
    assert remaining() == contract
    with patch.object(read_reuse, "CODE", "fixture-update"):
        assert remaining() != contract
    (e.cwd / "test_app.py").chmod(0o755)
    commit(e.cwd)
    result = (await send(e, m, chat(e, turn="mode-change"), part))["parts"][0]
    assert result["task_id"] != original["task_id"]
    await e.live[result["task_id"]]


@run
async def test_no_semantic_substitution(e):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    ref = chat(e, turn="changed")
    other = PART | {"criteria": ["Describe the subtraction"]}
    with (
        patch.object(read_reuse.local_order, "enabled", return_value=True),
        patch.object(read_reuse.local_order, "present", return_value=True),
        patch.object(
            read_reuse.local_order, "encode", return_value={"pairs": [[0, 1, 100]]}
        ),
    ):
        response = await send(e, m, ref, PART, other, other, semantic=True)
    assert response["similarity_hints"] == [{"parts": [0, 1], "score": 100}]
    a, b, c = response["parts"]
    assert a["source_task"] == t["task_id"]
    assert b["task_id"] == c["task_id"] and b["task_id"] != t["task_id"]
    await e.live[b["task_id"]]
    other_session = chat(e, session="another-session", turn="different")
    a = (await send(e, m, other_session))["parts"][0]
    assert a["task_id"] != t["task_id"]
    await e.live[a["task_id"]]


@run
async def test_missing_or_damaged_evidence(e):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    review = e.task(t["codex_rating"]["task"])
    files = e.data(t)[0]
    now = t["codex_rating"]["at"]

    def check(task=t, at=now):
        return read_reuse.verified(e, task, t["read_contract"], files, at)

    assert check()
    assert not check(at=now + read_reuse.TTL + 1)
    assert not check(at=now - 1)
    for changes in (
        {"summary": "replacement"},
        {"cleaned": True},
        {"mode": "BALANCED"},
        {"operator_rating": {"value": 1, "at": now, "stamp": supervision.stamp(t)}},
    ):
        assert not check(t | changes)
    for changes in (
        {"summary": "USEFUL app.py changed independently."},
        {"cleaned": True},
        {"analysis_verdict": -1},
        {"project": "demo", "attempts": []},
    ):
        e.save(review | changes)
        if changes.get("cleaned"):
            with pytest.raises(ValueError, match="cleaned"):
                check()
        else:
            assert not check()
    e.save(review)
    assert check()
    e.providers.save("provider/codex", enabled=False)
    with pytest.raises(ValueError):
        check()
    e.providers.save("provider/codex", enabled=True)
    assert check()
    (e.folder(t["task_id"]) / (t["result_revision"] + ".json")).write_text("{}")
    assert not check()
    ref = chat(e, turn="after-corruption")
    a = (await send(e, m, ref))["parts"][0]
    assert a["task_id"] != t["task_id"] and e.task(t["task_id"]) == t
    await e.live[a["task_id"]]


@run
async def test_policy_change_while_reading(e):
    _, m, ref = start(e)
    await rated(e, m, ref)
    ref = chat(e, turn="new")
    snapshot = trees.snapshot

    def revoked(*args, **kw):
        result = snapshot(*args, **kw)
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        return result

    with patch.object(trees, "snapshot", side_effect=revoked), pytest.raises(ToolError):
        await send(e, m, ref)
    assert len(e.all()) == 2
    assert not e.db.execute(
        "SELECT * FROM events WHERE event_type='ANALYSIS_REUSED'"
    ).fetchone()


@run
async def test_no_closed_scope_for_untrusted_requests(e):
    _, m, ref = start(e)
    for changes in (
        {"paths": ["../app.py"]},
        {"paths": [".env"]},
        {"kind": "task"},
        {"category": "final_review"},
        {"depends_on": ["any"]},
        {"paths": ["app.py", "app.py"]},
        {"provider": "strata"},
        {"task": "secret=fixture-secret-word"},
    ):
        with pytest.raises(ToolError):
            await send(e, m, ref, PART, PART | changes)
    for kw in ({"expected_revision": "0" * 40}, {"parts": []}, {"parts": [PART] * 9}):
        with pytest.raises(ToolError):
            await send(e, m, ref, **kw)
    with pytest.raises(ToolError):
        await send(e, m, "chat-0123456789ab")
    assert not e.all()


@run
async def test_ordinary_static_job_never_shares_closed_context(e):
    _, m, ref = start(e)
    a = (await send(e, m, ref))["parts"][0]["task_id"]
    args = PART | {
        "kind": "analyze",
        "category": "source_analysis",
        "role": "researcher",
        "mode": "SAFE",
        "static_read": True,
        "expected_revision": trees.head(e.cwd),
        "chat_ref": ref,
    }
    b = (await m.call_tool("project_delegate", args))[1]["task_id"]
    assert b != a and not e.task(b).get("read_contract")
    await e.close()


@run
async def test_removed_dependency_does_not_block_independent_part(e):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    await rated(e, m, ref, OTHER)
    (e.cwd / "test_app.py").unlink()
    commit(e.cwd)
    result = await send(e, m, chat(e, turn="removed"), OTHER, PART)
    a, b = result["parts"]
    assert a["status"] == "INPUT_UNAVAILABLE" and "task_id" not in a
    assert b["source_task"] == t["task_id"]
    assert len(e.all()) == 4


@run
async def test_old_content_returns(e):
    _, m, ref = start(e)
    first = await rated(e, m, ref)
    f = e.cwd / "app.py"
    original = f.read_bytes()
    f.write_bytes(b"def add(a,b): return a+b\n")
    commit(e.cwd)
    await rated(e, m, chat(e, turn="changed"))
    f.write_bytes(original)
    commit(e.cwd)
    a = (await send(e, m, chat(e, turn="restored")))["parts"][0]
    assert a["source_task"] == first["task_id"]
    assert len(e.all()) == 4


@run
async def test_execution_environment_was_different(e):
    _, m, ref = start(e)
    k = e.providers.adapters["kimi"]
    original = read_reuse.CODE

    async def replaced(*args):
        read_reuse.CODE = "replacement"
        return await inspect(*args)

    k.action = replaced
    try:
        i = (await send(e, m, ref))["parts"][0]["task_id"]
        await e.live[i]
    finally:
        read_reuse.CODE = original
        k.action = inspect
    supervision.tick(e)
    await e.live[e.all()[0]["task_id"]]
    supervision.tick(e)
    assert e.task(i).get("codex_rating")
    a = (await send(e, m, chat(e, turn="after-upgrade")))["parts"][0]
    assert a["task_id"] != i
    await e.live[a["task_id"]]


@run
async def test_restart_hit_never_scans_global_history(e):
    _, m, ref = start(e)
    t = await rated(e, m, ref)
    await e.close()
    from worker.engine import Engine

    again = Engine(e.cfg, e.cwd)
    configure(again, Fake("kimi", inspect), Fake("codex", inspect))
    again.daemon = True
    m = build(again)
    ref = chat(again, turn="restart")
    with patch.object(again, "all", side_effect=AssertionError("unbounded job read")):
        result = await send(again, m, ref)
    assert result["parts"][0]["source_task"] == t["task_id"]
    assert not any(a.calls for a in again.providers.adapters.values())
    await again.close()
