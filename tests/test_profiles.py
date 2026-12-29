import asyncio
from unittest.mock import patch

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from worker import context, profile_api, registry, routing, runtime, trees
from worker import profiles as pf
from worker.center import ORIGIN, app_for
from worker.engine import Engine, Job, client_dir
from worker.observe import record
from worker.server import build

from .test_system import e as e  # noqa: PLC0414
from .test_system import fixture, host, job, run


def put(e, pid="demo", kind="generic", text="", version=0):
    e.register(e.cfg.allowed_projects[pid].root, pid)
    src = f'schema_version=1\nproject_id="{pid}"\nproject_type="{kind}"\n' + text
    return pf.change(e, pid, src, version, commit=True)


def add(e, name):
    folder = e.cwd.parent / name
    folder.mkdir()
    second = fixture(folder)
    e.cfg.allowed_projects[name] = second.cfg.allowed_projects["demo"]
    second.db.close()


def test_hierarchy(e):
    assert len(pf.templates()) >= 19
    for name in pf.templates():
        p = pf.Profile(schema_version=1, project_id="demo", project_type=name)
        catalog = context.skill_catalog(e, p)
        assert catalog["kimi"] and "project-coordination" not in catalog["kimi"]
        assert "project-coordination" in catalog["codex"]
        for agent in ("codex", "kimi"):
            assert "project-coordination" not in context.selected(
                e, p, "testing", ["project-coordination"], agent
            )
    put(
        e,
        kind="infrastructure",
        text="max_kimi_workers=1\ntask_timeout_seconds=16\n[resources]\nmemory_mb=512",
    )
    p = pf.stored(e, "demo")[1]
    result = pf.effective(e, p, pf.Restrictions(task_timeout_seconds=10))
    assert result["values"]["safe"] and result["sources"]["safe"] == "type"
    assert (
        result["sources"]["memory_mb"] == "project"
        and result["values"]["memory_mb"] == 512
    )
    assert (
        result["sources"]["task_timeout_seconds"] == "task"
        and result["values"]["task_timeout_seconds"] == 10
    )
    assert set(result["values"]) == set(result["sources"])
    with pytest.raises(ValueError):
        pf.effective(e, p, pf.Restrictions(safe=False))
    with pytest.raises(ValueError):
        pf.effective(e, p, pf.Restrictions(max_kimi_workers=2))
    with pytest.raises(ValueError):
        pf.effective(e, p, pf.Restrictions(tools=["blender"]))


@pytest.mark.parametrize(
    "text",
    [
        "typo=1",
        "priority=9",
        "task_timeout_seconds=90",
        "[security]\npaid_api=true",
        "[security]\nallow_deploy=true",
        "[security]\nmandatory=false",
        '[routing.integration]\npreferred_agent="kimi"',
        '[skills]\nkimi=["kimi-integration"]',
        'knowledge=["../outside.md"]',
        'tools=["unknown"]',
        'tools=["../../tmp"]',
        "max_kimi_workers=true",
    ],
)
def test_invalid(e, text):
    with pytest.raises(ValueError):
        put(e, text=text)
    assert pf.stored(e, "demo")[0] == 0


def test_migration(e):
    e.register(e.cwd, "demo")
    x = pf.change(
        e, "demo", 'schema_version=0\nproject_id="demo"\ntype="library"', 0, commit=True
    )
    assert "schema_version = 1" in x["toml"]
    assert pf.change(e, "demo", x["toml"], 1, commit=True)["version"] == 1
    with pytest.raises(ValueError):
        pf.change(e, "demo", x["toml"], 0, commit=True)
    with pytest.raises(ValueError):
        pf.change(e, "demo", x["toml"].replace("demo", "foreign"), 1, commit=True)
    other = Engine(e.cfg, e.cwd)
    assert pf.stored(other, "demo")[1].project_type == "library"
    assert sum(x["event_type"] == "PROFILE_UPDATED" for x in other.events()) == 1


def test_nested(e):
    put(e)
    sub = e.cwd / "sub"
    sub.mkdir()
    (sub / ".git").write_text("gitdir: ../.git")
    ctx = client_dir.set(sub)
    try:
        assert registry.current(e) is None
        with pytest.raises(ValueError):
            e.project("demo")
        nested = registry.current(e, True)
        assert nested.startswith("watch-") and not registry.permit(e, nested)
        assert not profile_api.brief(e, nested)["kimi"]
        with pytest.raises(ValueError):
            context.generate(e, nested)
    finally:
        client_dir.reset(ctx)
    assert registry.current(e) == "demo"


def test_knowledge(e):
    (e.cwd / "README.md").write_text("Test architecture overview.")
    (e.cwd / "vite.config.ts").write_text("export default {}")
    (e.cwd / ".panopticat.toml").write_text(
        'project_type="infrastructure"\nallow_push=true'
    )
    trees.git(e.cwd, "add", ".")
    trees.git(
        e.cwd,
        "-c",
        "user.name=Tests",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-qm",
        "docs",
    )
    e.register(e.cwd, "demo")
    proposal, facts = context.generate(e, "demo")
    p = pf.parse(proposal, "demo")
    assert p.project_type == "web_application" and "Python" in p.technology_stack
    assert facts["assumptions"] and not p.security.allow_push
    assert pf.stored(e, "demo")[0] == 0
    data = context.knowledge(e, p, "architecture")
    assert data["stale"] and data["untrusted_matches"][0]["path"] == "README.md"
    p.verified_revision = trees.head(e.cwd)
    assert not context.knowledge(e, p)["stale"]


def test_custom_skill(e):
    base = e.root / "profile-skills/projects/demo"
    for role in ["codex", "kimi", "shared"]:
        name = "demo-" + role
        path = base / role / name
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: test\n---\nCheck fixtures."
        )
    put(
        e,
        text='[skills]\ncodex=["demo-codex"]\nkimi=["demo-kimi"]\nshared=["demo-shared"]',
    )
    p = pf.stored(e, "demo")[1]
    picked = context.selected(
        e, p, "testing", ["demo-codex", "demo-kimi", "demo-shared"]
    )
    assert (
        "demo-kimi" in picked and "demo-codex" not in picked and "demo-shared" in picked
    )
    assert not set(pf.GLOBAL) & picked.keys()
    file = base / "kimi/demo-kimi/SKILL.md"
    file.write_text(file.read_text() + " amended")
    with pytest.raises(ValueError):
        context.skill_files(e, p, picked)
    link = base / "kimi/link"
    link.symlink_to(file.parent)
    with pytest.raises(ValueError):
        context.catalog_path(e, p, "kimi", "link")
    with pytest.raises(ValueError):
        context.catalog_path(
            e, p.model_copy(update={"project_id": "other"}), "kimi", "demo-kimi"
        )


def test_routing(e):
    put(
        e,
        kind="web_application",
        text='milestones=["first"]\n[routing.testing]\nrequired_skills=["write-tests"]',
    )
    p = pf.stored(e, "demo")[1]
    assert routing.decide(e, p, "integration")["agent"] == "codex"
    assert routing.decide(e, p, "testing")["agent"] == "kimi"
    assert (
        routing.decide(e, p, "testing", required_tools=["blender"])["reason"]
        == "missing_tool"
    )
    assert (
        routing.decide(e, p, "testing", required_skills=["log-analyzer"])["agent"]
        == "codex"
    )
    with patch.object(e, "start"):
        i = e.submit(job(milestone="first", module="frontend"))["task_id"]
        with pytest.raises(ValueError):
            e.submit(job(milestone="missing"))
    assert any(i in m["tasks"] for m in profile_api.detail(e, "demo")["modules"])
    put(e, kind="web_application", text="kimi_enabled=false", version=1)
    assert routing.changed(e, e.task(i))
    assert e.task(i)["profile"]["version"] == 1


def test_scheduler(e):
    e.daemon = True
    add(e, "other")
    put(e, text="priority=3\nmax_kimi_workers=1")
    put(e, "other", text="priority=0")
    with patch.object(e, "start"):
        a = e.submit(job(kind="analyze", priority=1))["task_id"]
        b = e.submit(job(kind="analyze", priority=3))["task_id"]
        c = e.submit(
            Job(project="other", task="test", criteria=["ok"], kind="analyze")
        )["task_id"]
    assert routing.ready(e)[0] == b
    e.db.execute("INSERT INTO admissions VALUES('demo',6)")
    assert routing.ready(e)[0] == c
    profile_api.stage(e, "other", "PAUSED", 1, "web")
    assert routing.ready(e)[0] == b
    e.cancel(b)
    assert routing.ready(e)[0] == a


@run
async def test_switch_and_shared_quota(e):
    e.daemon = True
    add(e, "infra")
    add(e, "analysis")
    for pid, kind in [
        ("demo", "custom_game_engine"),
        ("infra", "infrastructure"),
        ("analysis", "reverse_engineering"),
    ]:
        put(e, pid, kind, 'group="suite"')
        root = e.cfg.allowed_projects[pid].root
        ctx = client_dir.set(root)
        try:
            record(e, root, {"kind": "SessionStart", "session": "one"})
            assert registry.current(e) == pid
            assert profile_api.brief(e, pid)["project_type"] == kind
            if pid != "demo":
                with pytest.raises(ValueError):
                    e.project("demo")
            skills = context.skill_catalog(e, pf.stored(e, pid)[1])
            assert ("infra-as-code" in skills["kimi"]) == (pid == "infra")
        finally:
            client_dir.reset(ctx)
    assert len(profile_api.detail(e, "demo")["repositories"]) == 3
    assert sum(x["event_type"] == "PROFILE_ACTIVATED" for x in e.events()) == 3
    seen = []

    async def quota(cfg, folder, prompt, sid, cmd):
        seen.append(prompt)
        raise runtime.Failure("quota")

    with patch.object(runtime, "invoke", quota):
        ids = [
            e.submit(Job(project=k, task="inspect", criteria=["report"]))["task_id"]
            for k in ("demo", "infra", "analysis")
        ]
        await asyncio.gather(*(e.live[i] for i in ids))
    assert len(seen) == 1 and "project=demo" in seen[0]
    assert all(e.task(i)["status"] == "WAITING_FOR_PROVIDER" for i in ids)
    assert e.availability()["state"] == "OPEN"
    for i in ids:
        with pytest.raises(ValueError):
            e.apply(i, "0" * 64)


@run
async def test_parallel_profiles(e):
    e.daemon = True
    add(e, "other")
    put(e, text="max_kimi_workers=1\ntask_timeout_seconds=11")
    put(e, "other", text="task_timeout_seconds=14")
    pending = asyncio.Event()
    calls = []

    async def work(cfg, folder, prompt, sid, cmd):
        calls.append((cfg.task_timeout, prompt))
        if len(calls) == 2:
            pending.set()
        await pending.wait()
        return "sid", {"summary": "ok"}, 10

    with patch.object(runtime, "invoke", work):
        ids = [
            e.submit(
                Job(project=k, task="inspect", criteria=["report"], kind="research")
            )["task_id"]
            for k in ("demo", "demo", "other")
        ]
        await asyncio.gather(*(e.live[i] for i in ids))
    assert {x[0] for x in calls[:2]} == {11, 14}
    assert all(("project=demo" in text) == (n == 11) for n, text in calls)
    assert e.cfg.task_timeout == 18


@run
async def test_mcp_profiles(e):
    m = build(e)
    assert {"git_repository","agent_providers"} <= {x.name for x in await m.list_tools()}
    for name, args in [
        ("project_discover", {}),
        ("project_profile", {"action": "generate", "version": 0}),
        ("project_skills", {}),
        ("project_knowledge", {}),
        ("project_manage", {"action": "tasks"}),
        ("project_routing_explain", {"category": "testing"}),
    ]:
        assert (await m.call_tool(name, args))[1]
    with pytest.raises(ToolError):
        await m.call_tool(
            "project_profile",
            {
                "action": "update",
                "version": 0,
                "text": 'schema_version=1\nproject_id="bad"',
            },
        )


@run
async def test_profile_control(e):
    e.register(e.cwd, "demo")
    app = app_for(e)
    url = "/api/profiles/demo"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        for role in ("read", "control"):
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            data = (await c.get(url)).json()
            assert data["version"] == 0 and len(data["templates"]) >= 19
            payload = {
                "action": "update",
                "version": 0,
                "text": data["toml"] + "priority=2\n",
            }
            assert (await c.post(url, json=payload)).status_code == 403
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                "csrf"
            ] or "invalid"
            assert (await c.post(url, json=payload)).status_code == (
                200 if role == "control" else 403
            )
        assert (await c.post(url, json=payload)).status_code == 409
        assert (await c.get("/api/monitor")).json()["projects"][0]["priority"] == 2


@host
@run
async def test_tool_surface(e):
    put(e, text="tools=[]")
    cfg = routing.execution(e, {"profile": routing.snapshot(e, job())})
    _, _, r = await runtime.offline(
        cfg, {}, command="test ! -e /usr/bin/node && git --version && python3 --version"
    )
    assert r["code"] == 0
    put(e, kind="web_application", text='tools=["node"]', version=1)
    cfg = routing.execution(e, {"profile": routing.snapshot(e, job())})
    _, _, r = await runtime.offline(cfg, {}, command="node --version")
    assert r["code"] == 0


@host
@run
async def test_profile_changed_after_approval(e):
    from .test_system import fix, pages, submit

    with patch.object(runtime, "invoke", fix):
        t = await submit(e)
        i = t["task_id"]
        rev = t["result_revision"]
        assert (await e.test(i))["exit"] == 0
        pages(e, i)
        e.approve(i, rev, "reviewed original profile")
        put(e, kind="infrastructure")
        with pytest.raises(ValueError, match="policy changed"):
            e.apply(i, rev)
        assert not e.task(i)["approval"] and e.task(i)["status"] == "REVIEW_PENDING"
        with pytest.raises(ValueError, match="SAFE"):
            await e.test(i)


@run
async def test_revoked_does_not_block(e):
    add(e, "other")
    e.daemon = True
    with patch.object(e, "start"):
        first = e.submit(job(priority=5))["task_id"]
        second = e.submit(Job(project="other", task="test", criteria=["ok"]))["task_id"]
    e.cfg.allowed_projects["demo"].identity = "different"
    assert routing.ready(e)[0] == second
    await e.schedule(first)
    assert e.get(first)["reason"] == "access_revoked"


def test_held_slot_other_project(e):
    add(e, "other")
    e.daemon = True
    put(e, text="priority=5\nmax_kimi_workers=1")
    with patch.object(e, "start"):
        first = e.submit(job())["task_id"]
        other = e.submit(Job(project="other", task="test", criteria=["ok"]))["task_id"]
    assert routing.ready(e)[0] == first
    with e.slot("BALANCED", {"project": "demo", "task_id": "review"}):
        assert routing.ready(e)[0] == other
    assert routing.ready(e)[0] == first


def test_tighter_runtime(e):
    put(e, kind="web_application", text='tools=["node"]')
    t = {"profile": routing.snapshot(e, job()), "project": "demo"}
    put(
        e,
        kind="web_application",
        text="tools=[]\ntask_timeout_seconds=8\n[resources]\nmemory_mb=320",
        version=1,
    )
    cfg = routing.execution(e, t)
    assert (
        not cfg._tools
        and cfg.task_timeout == 8
        and cfg.resource_limits.memory_mb == 320
    )
    assert t["profile"]["tools"] == ["node"]


def test_mount_only_selected_skills(e):
    put(e, kind="web_application")
    with patch.object(e, "start"):
        i = e.submit(job(category="testing"))["task_id"]
    ctx = runtime.job_context.set((e, i))
    try:
        with (
            patch.object(runtime, "managed", return_value=""),
            patch.object(runtime, "KHOME", e.root / "fake"),
        ):
            args = runtime.carrier(e.cfg, e.folder(i), e.root / "w", None)
        assert "/skills/write-tests/SKILL.md" in args
        assert "/skills/infra-as-code/SKILL.md" not in args
        assert not any("orchestrator" in x for x in args)
    finally:
        runtime.job_context.reset(ctx)


@run
async def test_lost_probe_after_revocation(e):
    e.daemon = True
    with patch.object(e, "start"):
        i = e.submit(job())["task_id"]
    t = e.get(i)
    t["status"] = "RUNNING"
    e.save(t)
    e.db.execute("UPDATE breaker SET state='HALF_OPEN',probe=?", (i,))
    e.cfg.allowed_projects.clear()
    await e.recover()
    assert e.get(i)["reason"] == "access_revoked"
    assert not e.availability()["probe"]
    assert e.availability()["state"] == "OPEN"


def test_tool_baseline(e):
    put(e, text="tools=[]")
    p = pf.stored(e, "demo")[1]
    result = routing.decide(e, p, "testing", required_tools=["git"])
    assert result["agent"] == "kimi"
    assert context.tools(["../bin/git", "/usr/bin/git"])["available"] == []
    assert "git" in pf.effective(e, p)["values"]["baseline_tools"]


def test_reject_unverified_docs(e):
    with pytest.raises(ValueError, match="unverified documentation"):
        put(
            e,
            text='knowledge=["missing.md"]\nverified_revision="'
            + trees.head(e.cwd)
            + '"',
        )


def test_repository_skills_not_exported(e):
    path = e.cwd / "skills/codex/private/SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("fixture")
    trees.git(e.cwd, "add", "skills")
    trees.git(
        e.cwd,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-qm",
        "project skills",
    )
    files = trees.snapshot(e.project("demo"), trees.head(e.cwd), e.cfg.bound)
    assert "skills/codex/private/SKILL.md" not in files
    with pytest.raises(ValueError):
        trees.pathcheck("skills/codex/private/SKILL.md")


def test_examples(e):
    import tomllib

    from worker.policy import ROOT

    examples = sorted((ROOT / "docs/examples").glob("*.toml"))
    assert len(examples) == 4
    for f in examples:
        text = f.read_text()
        pid = tomllib.loads(text)["project_id"]
        p = pf.parse(text, pid)
        pf.effective(e, p)
        assert pf.parse(pf.dump(p), pid) == p


def test_transport_preserves_omissions():
    from worker.ipc import wire_args

    jobs = [
        job(restrictions={"max_kimi_workers": 1}),
        job(restrictions={"safe": False}),
    ]
    assert [row["restrictions"] for row in wire_args({"jobs": jobs})["jobs"]] == [
        {"max_kimi_workers": 1},
        {"safe": False},
    ]


def test_archive_explained(e):
    put(e, text='lifecycle_stage="ARCHIVED"')
    decision = routing.decide(e, pf.stored(e, "demo")[1], "testing")
    assert decision["reason"] == "archived_project" and decision["agent"] == "codex"
    assert not profile_api.brief(e, "demo")["kimi"]
    with pytest.raises(ValueError, match="archived project"):
        e.submit(job())


@run
async def test_removed_milestone(e):
    from worker.board import lookup
    from worker.center import Action, perform

    put(e, text='milestones=["Ship"]')
    perform(
        e,
        Action(
            action="card_create",
            id="demo",
            card={"title": "planning", "milestone": "Ship"},
        ),
    )
    m = build(e)
    card = (await m.call_tool("project_manage", {"action": "tasks"}))[1]["tasks"][0]
    assert card["milestone"] == "Ship"
    with patch.object(e, "start"):
        i = e.submit(job(milestone="Ship"))["task_id"]
    put(e, text="milestones=[]", version=1)
    assert e.task(i)["milestone"] == "Ship"
    updated = lookup(e, card["task_id"])
    assert updated["version"] == 2 and updated["milestone"] is None
    perform(
        e,
        Action(
            action="card_update",
            id=card["task_id"],
            version=2,
            card={"title": "updated"},
        ),
    )
