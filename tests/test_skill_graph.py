"""Private temporary catalogs and controlled adapters. Never dispatch a model."""

from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from worker import context, local_order, memory, profiles, runtime, semantic
from worker.engine import Job
from worker.server import build

from .test_profiles import put
from .test_providers import Fake, configure
from .test_static_read import delegate, inspect, request, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

RULES = """
[skill_policy.requires]
geometry=["physics"]
physics=["verify"]
"""


def update(e, text=RULES):
    version, profile = profiles.stored(e, "demo")
    return profiles.change(
        e, "demo", profiles.dump(profile) + text, version, commit=True
    )


def test_round_trip_and_scope(e):
    files = setup(e)
    name = "render.gpu+low"
    path = files["physics"].parent.parent / name
    path.mkdir()
    (path / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: read fixture\n---\nКраткая проверка"
    )
    result = put(
        e,
        version=1,
        text=f'[skills]\nshared=["{name}", "physics"]\n[skill_policy.requires]\n"{name}"=["physics"]',
    )
    p = profiles.stored(e, "demo")[1]
    assert p.skill_policy.requires == {name: ["physics"]}
    assert result["effective"]["sources"]["skill_policy"] == "project"
    assert profiles.dump(p) == result["toml"]
    assert list(context.selected(e, p, "testing", [name], "codex")) == ["physics", name]


@pytest.mark.parametrize(
    "text",
    [
        'requires.geometry=["physics"]\nrequires.physics=["geometry"]',
        'requires.geometry=["unknown"]',
        'requires.geometry=["worker-only"]',
        'requires.client-only=["worker-only"]',
        'requires.geometry=["project-coordination"]',
        'requires.geometry=["physics","physics"]',
        'requires.geometry=["physics"]\nconflicts.physics=["geometry"]',
        'requires.geometry=["physics","verify"]\nconflicts.physics=["verify"]',
        'conflicts.physics=["physics"]',
        'forbidden=["physics"]\nrequires.geometry=["physics"]',
        'forbidden=["verify"]',
        'forbidden=["task-report"]',
        'forbidden=["kimi-reviewer"]',
        "max_bytes=32769",
        "max_bytes=1",
    ],
)
def test_invalid_policy(e, text):
    setup(e)
    with pytest.raises(ValueError):
        update(e, "[skill_policy]\n" + text + "\n")
    assert profiles.stored(e, "demo")[0] == 1


@run
async def test_mcp_and_mandatory_reads(e):
    setup(e)
    update(e)
    m = build(e)
    opts = {
        "action": "resolve",
        "agent": "codex",
        "category": "testing",
        "name": "geometry",
    }
    result = (await m.call_tool("project_skills", opts))[1]
    assert result["dependencies"] == ["verify", "physics"]
    assert len(result["digest"]) == 64 and "Use units" in result["instructions"]

    async def read_all(cfg, folder, prompt, sid, execute):
        assert "physics" in prompt
        await execute({"tool": "read_skill", "name": "physics"})
        return await inspect(cfg, folder, prompt, sid, execute)

    configure(e, Fake("codex", read_all))
    done = await delegate(e, provider="codex")
    assert done["status"] == "COMPLETED"
    assert done["profile"]["required_skills"] == ["geometry", "physics", "verify"]
    assert (
        sorted(done["attempts"][0]["inspection"]["skills_read"])
        == done["profile"]["required_skills"]
    )
    configure(e, Fake("codex", inspect))
    missing = await delegate(e, provider="codex", task="Read again")
    assert missing["status"] != "COMPLETED" and not missing.get("summary")


@run
async def test_conflict_blocks_only_incompatible_provider(e):
    setup(e)
    update(e, '[skill_policy.conflicts]\ngeometry=["write-tests"]')
    kimi = Fake("kimi", inspect)
    configure(e, Fake("codex", inspect), kimi)
    m = build(e)
    with pytest.raises(ToolError):
        await m.call_tool(
            "project_skills",
            {
                "action": "resolve",
                "category": "testing",
                "agent": "kimi",
                "name": "geometry",
            },
        )
    result = await delegate(e)
    assert result["profile"]["skill_blocks"] == {"kimi": "conflict"}
    assert result["owner"] == "codex" and result["status"] == "COMPLETED"
    assert not kimi.calls


@run
async def test_queued_dependency_change(e):
    setup(e)
    c = Fake("codex", inspect)
    configure(e, c)
    with patch.object(e, "start"):
        key = e.submit(
            Job(project="demo", **request(e, provider="codex")), shared_scope=True
        )["task_id"]
    update(e)
    await e.schedule(key)
    assert not c.calls and e.task(key)["status"] == "FAILED"
    assert e.task(key)["reason"] == "profile_changed"


def test_mount_immutable_snapshot(e):
    files = setup(e)
    update(e)
    with patch.object(e, "start"):
        key = e.submit(
            Job(
                project="demo",
                category="testing",
                task="check",
                criteria=["ok"],
                required_skills=["geometry"],
            )
        )["task_id"]
    token = runtime.job_context.set((e, key))
    try:
        with (
            patch.object(runtime, "managed", return_value=""),
            patch.object(runtime, "KHOME", e.root / "fake"),
        ):
            args = runtime.carrier(e.cfg, e.folder(key), e.root / "test-socket", None)
        i = args.index("/skills/physics/SKILL.md")
        assert args[i - 2] == "--ro-bind" and args[i - 1] != str(files["physics"])
        expected = files["physics"].read_bytes()
        files["physics"].write_bytes(expected + b" new")
        assert runtime.Path(args[i - 1]).read_bytes() == expected
    finally:
        runtime.job_context.reset(token)


@host
@run
async def test_ranking_joint_dependencies_conflicts_and_budget(e):
    files = setup(e)
    budget = sum(len(files[k].read_bytes()) for k in ("geometry", "physics", "verify"))
    update(
        e,
        f"""[skill_policy]
max_bytes={budget}
forbidden=["worker-only"]
[skill_policy.requires]
geometry=["physics"]
physics=["verify"]
[skill_policy.conflicts]
client-only=["geometry"]
""",
    )
    p = profiles.stored(e, "demo")[1]
    index = context.catalog(e, p)
    assert "worker-only" not in index.names()["kimi"]
    fixed = index.bundle("testing", ["verify"], "codex")
    hints, meta = index.suggest(
        fixed,
        [{"name": "geometry"}, {"name": "physics"}, {"name": "client-only"}],
        3,
        "codex",
    )
    assert len(hints) == 1 and hints[0]["dependencies"] == ["physics"]
    assert meta["proposed_bytes"] == budget and meta["excluded"] == [
        {"name": "client-only", "reason": "conflict"}
    ]
    assert index.bundle("testing", ["geometry"], "kimi").blocked == "budget"
    with patch.object(local_order, "present", return_value=False):
        result = await semantic.inspect(
            e,
            "demo",
            semantic.Inspect(
                action="skills",
                agent="codex",
                query="geometry client-only",
                category="testing",
            ),
            client=True,
        )
    assert result["advisory_only"] and not e.all()
    assert result["skill_selection"]["proposed_bytes"] <= budget
    assert len(result["recommendations"]) == 1
    assert "worker-only" not in str(result) and "Use units" not in str(result)
    assert result["skill_selection"]["excluded"]


def test_over_budget_skips_to_next_candidate(e):
    files = setup(e)
    paths = ["physics", "verify"]
    allowed = sum(len(files[k].read_bytes()) for k in paths)
    update(e, f'[skill_policy]\nmax_bytes={allowed}\nrequires.geometry=["physics"]')
    index = context.catalog(e, profiles.stored(e, "demo")[1])
    fixed = index.bundle("testing", ["verify"], "codex")
    picked, meta = index.suggest(
        fixed, [{"name": "geometry"}, {"name": "physics"}], 1, "codex"
    )
    assert [r["name"] for r in picked] == ["physics"]
    assert meta["excluded"] == [{"name": "geometry", "reason": "budget"}]
    assert meta["proposed_bytes"] == allowed


@host
@run
async def test_advisory_changed_bytes(e):
    files = setup(e)
    update(e)
    e.cfg.local_order = True

    async def rotate(*args, **kwargs):
        path = files["physics"]
        path.write_text(path.read_text() + " More details.")
        raise ValueError("unavailable")

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "cached_embed", side_effect=rotate),
        pytest.raises(ValueError, match="candidates changed"),
    ):
        await semantic.inspect(
            e, "demo", semantic.Inspect(action="skills", query="geometry")
        )


def test_new_category_bundle_invalidates_empty_selection(e):
    files = setup(e)
    directory = files["verify"].parent.parent / "infra-as-code"
    directory.mkdir()
    (directory / "SKILL.md").write_text(
        "---\nname: infra-as-code\ndescription: read fixture\n---\nRead configuration."
    )
    put(
        e,
        version=1,
        text='[skills]\nshared=["infra-as-code","verify"]\n[skill_policy.requires]\ninfra-as-code=["verify"]',
    )
    p = profiles.stored(e, "demo")[1]
    stale = {"category": "infrastructure", "codex_selected": {}, "required_skills": []}
    assert not context.matches_selection(e, p, stale, "codex")
    stale["codex_selected"] = context.selected(e, p, "infrastructure", agent="codex")
    assert not context.matches_selection(e, p, stale, "codex")
    stale["skill_reads"] = {"codex": ["verify"]}
    assert context.matches_selection(e, p, stale, "codex")


def test_utf8_default_ceiling(e):
    files = setup(e)
    update(e)
    for name, size in zip(
        ("geometry", "physics", "verify"), (12000, 12000, 8768), strict=True
    ):
        f = files[name]
        extra = size - len(f.read_bytes())
        f.write_text(f.read_text() + "я" * (extra // 2) + " " * (extra % 2))
    p = profiles.stored(e, "demo")[1]
    with_budget = context.catalog(e, p).bundle("testing", ["geometry"], "codex")
    assert not with_budget.blocked and with_budget.size == 32768
    files["physics"].write_text(files["physics"].read_text() + "!")
    assert (
        context.catalog(e, p).bundle("testing", ["geometry"], "codex").blocked
        == "budget"
    )


@run
async def test_conflict_for_both_waits(e):
    setup(e)
    update(e, '[skill_policy.conflicts]\ngeometry=["verify"]')
    c, k = Fake("codex", inspect), Fake("kimi", inspect)
    configure(e, c, k)
    t = await delegate(e)
    assert not c.calls and not k.calls
    assert (t["status"], t["reason"]) == ("WAITING_FOR_PROVIDER", "skill_policy")


@run
async def test_provider_specific_static_prerequisite(e):
    setup(e)
    update(e, '[skill_policy.requires]\nwrite-tests=["physics"]')
    configure(e, Fake("kimi", inspect), Fake("codex", inspect))
    t = await delegate(e, provider="kimi")
    assert t["profile"]["skill_reads"] == {"kimi": ["physics"]}
    assert t["attempts"][0]["provider"] == "kimi"
    assert "physics" not in t["attempts"][0]["inspection"]["skills_read"]
    assert t["status"] != "COMPLETED" or t["owner"] == "codex"

    async def complete(cfg, folder, prompt, sid, execute):
        assert "physics" in prompt
        await execute({"tool": "read_skill", "name": "physics"})
        return await inspect(cfg, folder, prompt, sid, execute)

    configure(e, Fake("kimi", complete), Fake("codex", inspect))
    ok = await delegate(e, provider="kimi", task="Read with prerequisites")
    assert ok["status"] == "COMPLETED" and ok["owner"] == "kimi"
    configure(e, Fake("codex", inspect))
    other = await delegate(e, provider="codex", task="Independent provider")
    assert other["status"] == "COMPLETED"


@run
async def test_dependency_digest_prevents_read_reuse(e):
    from . import test_read_reuse as reuse

    files, m, ref = reuse.start(e)
    update(e)
    part = reuse.PART | {"required_skills": ["geometry"]}
    t = await reuse.rated(e, m, ref, part)
    hit = (await reuse.send(e, m, reuse.chat(e, turn="again"), part))["parts"][0]
    assert hit["status"] == "REUSED"
    f = files["physics"]
    f.write_text(f.read_text() + " changed")
    new = (await reuse.send(e, m, reuse.chat(e, turn="changed"), part))["parts"][0]
    assert new["task_id"] != t["task_id"]
    await e.live[new["task_id"]]


def test_owned_category_keeps_local_requirements(e):
    from worker import routing

    setup(e)
    update(
        e,
        '[routing.security_review]\nallowed_agents=["codex"]\npreferred_agent="codex"\nrequired_skills=["geometry"]\nrisk_level="critical"\n'
        + RULES,
    )
    p = profiles.stored(e, "demo")[1]
    r = routing.decide(e, p, "security_review")
    assert r["agent"] == "codex" and r["safe"] and not r["parallel"]
    assert r["required_skills"] == ["geometry", "physics", "verify"]


def test_foreign_advisory_root_excluded(e):
    setup(e)
    p = profiles.stored(e, "demo")[1]
    index = context.catalog(e, p)
    fixed = index.bundle("testing", ["verify"], "codex")
    picked, meta = index.suggest(
        fixed,
        [{"name": "worker-only"}, {"name": "unknown"}, {"name": "geometry"}],
        2,
        "codex",
    )
    assert [s["name"] for s in picked] == ["geometry"]
    assert "worker-only" not in str(meta)


@run
async def test_mcp_profile_rollback_and_stale_version(e):
    setup(e)
    m = build(e)

    async def profile(action, **fields):
        return (await m.call_tool("project_profile", {"action": action, **fields}))[1]

    old = await profile("get")
    assert "skill_policy" not in old["toml"]
    await profile("update", version=old["version"], text=old["toml"] + RULES)
    current = await profile("get")
    assert "skill_policy" in current["toml"]
    with pytest.raises(ToolError, match="stale profile"):
        await profile("update", **old)
    for action in ("validate", "diff", "update"):
        report = await profile(action, version=current["version"], text=old["toml"])
        assert "skill_policy" in report["diff"]
    restored = await profile("get")
    assert restored["toml"] == old["toml"] and restored["version"] == old["version"] + 2


def test_catalog_symlink_or_hardlink_rejected(e):
    files = setup(e)
    p = profiles.stored(e, "demo")[1]
    path = files["physics"]
    alternate = path.with_name("swapped")
    path.rename(alternate)
    path.symlink_to(alternate)
    with pytest.raises(ValueError, match="unsafe skill"):
        context.catalog(e, p)
    path.unlink()
    path.hardlink_to(alternate)
    with pytest.raises(ValueError, match="unsafe skill"):
        context.catalog(e, p)


@host
@run
async def test_throttled_advisory_retains_lexical_and_required(e):
    from worker import lab_workloads

    setup(e)
    update(e)
    e.cfg.local_order = True
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "cached_embed", side_effect=lab_workloads.Busy()),
    ):
        r = await semantic.inspect(
            e,
            "demo",
            semantic.Inspect(action="skills", category="testing", query="geometry"),
        )
    assert r["mode"] == "BUSY" and r["policy_selected"] == ["verify"]
    assert r["recommendations"][0]["name"] == "geometry"
    assert r["recommendations"][0]["dependencies"] == ["physics"]
    assert r["recommendations"][0]["cosine"] is None and not e.all()


@host
@run
async def test_pilot_control_runs_without_npu(e):
    from .skill_pilot import pilot

    with patch.object(local_order, "exchange", side_effect=AssertionError):
        report = await pilot(e, False)
    assert report["activated"] == 0 and "NPU" not in report
    assert report["POLICY"]["mandatory_hits"] == report["TEXT"]["mandatory_hits"] == 8
    assert report["POLICY"]["irrelevant"] == 0
    assert report["POLICY"]["exact_sets"] == 2


def test_pilot_rejects_unexpected_limits_and_busy_device(e):
    from types import SimpleNamespace

    from . import skill_pilot

    with (
        patch.object(skill_pilot, "device_guard"),
        patch.object(skill_pilot.subprocess, "run") as show,
    ):
        for state, interval, burst, ok in (
            ("inactive", "10s", 5, True),
            ("active", "10s", 5, False),
            ("failed", "10s", 5, False),
            ("inactive", "15s", 5, False),
            ("inactive", "10s", 3, False),
        ):
            show.side_effect = [
                SimpleNamespace(stdout="ActiveState=active\n"),
                SimpleNamespace(
                    stdout=f"StartLimitIntervalUSec={interval}\nActiveState={state}\nStartLimitBurst={burst}\n"
                ),
            ]
            if ok:
                skill_pilot.preflight(e)
            else:
                with pytest.raises(ValueError, match="device limits"):
                    skill_pilot.preflight(e)
