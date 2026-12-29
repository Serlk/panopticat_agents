from unittest.mock import patch

import pytest

from worker import admin, center, cloud, profile_api, provider_api, trees, workload_cost
from worker import supervision as sv
from worker.engine import Engine

from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, job, pages, run, submit


def inherit(e):
    e.cfg.allowed_projects = {}
    e.cfg.registered_cloud_providers = ["codex", "kimi"]
    return e.register(e.cwd, "demo")


def test_pin_and_denial(e):
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        pid = inherit(e)
        assert (
            e.project(pid).providers == ["codex", "kimi"] and e.project(pid).safe_only
        )
        assert profile_api.summary(e, pid)["cloud_default"] and not e.project(pid).test
        assert admin.enrollment(e)["inherited"]
        assert not cloud.policy(e, "unknown")
        assert not e.all()
        assert Engine(e.cfg, e.cwd).project(pid).identity == admin.identity(e.cwd)
        denied = e.root / ("deny-" + admin.identity(e.cwd))
        denied.touch()
        assert not cloud.policy(e, pid)
        denied.unlink()
        (e.cwd / ".git").rename(e.cwd / ".old")
        trees.git(e.cwd, "init", "-q")
        e.register(e.cwd, pid)
        assert not cloud.policy(e, pid)


def test_explicit_and_unregistered(e):
    e.cfg.registered_cloud_providers = ["codex", "kimi"]
    assert e.project("demo").providers == ["kimi"]
    e.cfg.allowed_projects = {}
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        assert not cloud.policy(e, "demo")
        (e.cwd / ".git/refs").rename(e.cwd / ".git/unsafe")
        (e.cwd / ".git/refs").symlink_to(e.cwd / ".git/unsafe")
        e.register(e.cwd, "demo")
        assert not cloud.policy(e, "demo")
        (e.cwd / ".git/refs").unlink()
        (e.cwd / ".git/unsafe").rename(e.cwd / ".git/refs")
        e.register(e.cwd, "demo")
        assert cloud.policy(e, "demo")
        e.cfg.registered_cloud_providers = []
        assert not cloud.policy(e, "demo")


@host
@run
async def test_registered_source_and_test_policy(e):
    configure(e, Fake("codex"), Fake("kimi"))
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        (e.cwd / "local.txt").write_text("untracked")
        inherit(e)
        p = e.project("demo")
        tree = trees.snapshot(p, trees.pinned(p)[0], e.cfg.bound)
        assert set(tree) == {"app.py", "test_app.py"}
        t = await submit(e, provider="codex")
        assert t["phase"] == "plan" and t["status"] == "REVIEW_PENDING"
        with pytest.raises(ValueError, match="TEST_POLICY_REQUIRED"):
            await e.test(t["task_id"])


@host
@run
async def test_background_readonly_gate(e):
    async def inspect(cfg, folder, prompt, sid, execute):
        assert "a+b" in prompt
        assert (await execute("grep 'a+b' app.py"))["code"] == 0
        return "s", {"summary": "ISSUES missing overflow test"}, 100

    c, k = Fake("codex", inspect), Fake("kimi", fix)
    configure(e, c, k)
    e.cfg.codex_supervision = True
    e.daemon = True
    t = await submit(e, provider="kimi")
    assert t["status"] == "REVIEW_PENDING"
    sv.tick(e)
    a = e.all()[0]
    assert workload_cost.source(a) == "CHANGE_REVIEW"
    assert a["advisory"]["digest"] == t["result_revision"]
    sv.tick(e)
    await e.live[a["task_id"]]
    report = sv.status(e)
    assert report["reports"][0]["status"] == "COMPLETED"
    assert report["samples"][0]["concern"] and report["samples"][0]["total"] == 0
    assert len(c.calls) == 1 and len(k.calls) == 1
    sv.tick(e)
    assert len(e.all()) == 2
    i = t["task_id"]
    assert not e.task(i).get("reviewed") and not e.task(i).get("approval")
    with pytest.raises(ValueError):
        e.apply(i, t["result_revision"])
    assert (await e.test(i))["exit"] == 0
    pages(e, i)
    e.approve(i, t["result_revision"], "Independent diff and test checked")
    assert e.apply(i, t["result_revision"])["status"] == "APPLIED"
    assert sv.outcome(e.task(i)) == 1


@host
@run
async def test_stale_review_and_no_fallback(e):
    c, k = Fake("codex", "quota"), Fake("kimi", fix)
    configure(e, c, k)
    e.cfg.codex_supervision = True
    e.daemon = True
    t = await submit(e, provider="kimi")
    sv.tick(e)
    a = e.all()[0]
    await e.live[a["task_id"]]
    assert e.get(a["task_id"])["status"] == "FAILED"
    assert len(k.calls) == 1
    t["result_revision"] = "0" * 64
    e.save(t)
    assert sv.status(e)["reports"][0]["stale"]
    assert not sv.outcome(t)


@run
async def test_operator_and_learning(e):
    c, k = Fake("codex"), Fake("kimi")
    configure(e, c, k)
    e.providers.save("chains", researcher=["codex", "kimi"])
    opts = {"kind": "analyze", "role": "researcher"}
    for _ in range(3):
        t = await submit(e, provider="kimi", **opts)
        assert sv.outcome(t) is None
        with pytest.raises(ValueError):
            sv.rate(e, t["task_id"], "bad", 1)
        center.perform(
            e,
            center.Action(
                action="operator_rating",
                id=t["task_id"],
                result_stamp=sv.stamp(t),
                value=1,
            ),
        )
    task = await submit(e, **opts)
    assert task["owner"] == "kimi" and task["reason"].startswith("adaptive")
    assert (await submit(e, **opts, risk="critical"))["owner"] == "codex"
    assert (await submit(e, **opts, complexity="large"))["owner"] == "codex"
    assert (await submit(e, **opts, provider="codex"))["owner"] == "codex"
    sv.rate(e, task["task_id"], sv.stamp(task), -1)
    assert (await submit(e, **opts))["owner"] == "codex"


@host
@run
async def test_strata_scope(e):
    class Local(Fake):
        def models(self, cfg):
            return [cfg.strata.model]

        async def invoke(self, *args, guard):
            guard()
            return await super().invoke(*args)

    configure(e, Fake("codex"), Local("strata", local=True))
    e.cfg.strata.enabled = True
    e.cfg.allowed_projects["demo"].strata_readonly = True
    e.providers.save("chains", researcher=["codex", "strata"])
    opts = {
        "kind": "analyze",
        "role": "researcher",
        "paths": ["app.py"],
        "complexity": "small",
    }
    for _ in range(3):
        t = await submit(e, provider="strata", local_only=True, **opts)
        sv.rate(e, t["task_id"], sv.stamp(t), 1)
    assert not sv.small_local(e, job(**(opts | {"paths": []})))
    assert not sv.small_local(e, job(**opts, risk="critical"))
    assert not sv.small_local(e, job(**opts, category="security_review"))
    assert (await submit(e, **opts))["owner"] == "codex"
    action = provider_api.Action(
        action="submit",
        project="demo",
        task="read",
        criteria=["report"],
        request_id="e" * 32,
        **opts,
    )
    res = await provider_api.perform(e, action)
    i = res["task_id"]
    await e.live[i]
    assert (
        e.task(i)["owner"] == "strata"
        and e.task(i)["local_only"]
        and e.task(i)["read_index"]
    )
    assert (await provider_api.perform(e, action))["task_id"] == i


def test_no_cross_project_or_unverified_learning(e):
    ratings = []
    for n in range(3):
        t = {
            "task_id": str(n),
            "owner": "kimi",
            "kind": "task",
            "role": "developer",
            "category": "routine_implementation",
            "phase": "task",
            "project": "demo",
            "authors": ["kimi"],
            "approval": "x",
            "tested": "x",
            "result_revision": "x",
            "status": "APPLIED",
            "tests": [{"at": 1, "exit": 0}],
            "decision": {
                "result": "x",
                "task": str(n),
                "reviewer": "codex",
                "test_at": 1,
            },
        }
        ratings.append(t)
    from worker.profiles import stored

    p = stored(e, "demo")[1]
    incoming = dict(
        ratings[-1],
        status="QUEUED",
        mode="SAFE",
        phase="plan",
        provider="auto",
        owner="unassigned",
        attempts=[],
    )
    candidates = [(0, "codex"), (1, "kimi")]
    assert sv.adjust(e, incoming, p, ratings, candidates)[0] == "kimi"
    assert not sv.adjust(e, dict(incoming, project="other"), p, ratings, candidates)
    assert not sv.adjust(e, dict(incoming, category="testing"), p, ratings, candidates)
    assert not sv.adjust(e, dict(incoming, risk="critical"), p, ratings, candidates)
    assert not sv.adjust(e, incoming, p, ratings, [(1, "codex")])
    ratings[0]["decision"]["reviewer"] = "kimi"
    assert not sv.adjust(e, incoming, p, ratings, candidates)
    ratings[1]["result_revision"] = "bad"
    assert not sv.outcome(ratings[1])
    ratings[2]["iterations"] = 1
    assert sv.outcome(ratings[2]) == -1


@host
@run
async def test_advisory_revoked_paths_and_pause(e):
    async def delete(cfg, folder, prompt, sid, execute):
        assert (await execute("rm app.py"))["code"] == 0
        return "s", {"summary": "deleted"}, 2

    c, k = Fake("codex"), Fake("kimi", delete)
    configure(e, c, k)
    e.cfg.codex_supervision = True
    e.daemon = True
    t = await submit(e, provider="kimi")
    center.perform(e, center.Action(action="paused", value=True))
    with patch.object(e, "all", side_effect=AssertionError):
        sv.tick(e)
        assert e.supervision_tick and e.supervision_state == "paused"
    assert len(e.all()) == 1
    center.perform(e, center.Action(action="paused", value=False))
    sv.tick(e)
    a = e.all()[0]
    e.cfg.allowed_projects["demo"].exclude = ["app.py"]
    await e.live[a["task_id"]]
    assert e.get(a["task_id"])["status"] == "FAILED"
    assert not c.calls and len(k.calls) == 1
    assert e.get(t["task_id"])["status"] == "REVIEW_PENDING"


@host
@run
async def test_default_for_registered_link_requires_both_roots(e):
    from worker import context
    from worker.engine import Job

    configure(e, Fake("codex"), Fake("kimi"))
    linked = e.cwd.parent / "linked"
    trees.git(e.cwd, "worktree", "add", "--detach", str(linked), "HEAD")
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        e.daemon = True
        e.cfg.allowed_projects = {}
        e.cfg.registered_cloud_providers = ["codex", "kimi"]
        lid = e.register(linked, watch=True)
        assert not cloud.policy(e, lid)
        parent = e.register(e.cwd, watch=True)
        e.register(linked, watch=True)
        p = e.project(lid)
        assert isinstance(p, cloud.Linked) and p.safe_only and not p.test
        assert p.layout.common == e.cwd / ".git"
        assert set(context.inventory(e, lid)[2]) == {"app.py", "test_app.py"}
        i = e.submit(
            Job(
                project=lid,
                task="inspect",
                criteria=["test"],
                kind="analyze",
                provider="codex",
            )
        )["task_id"]
        await e.live[i]
        t = e.task(i)
        assert t["status"] == "COMPLETED"
        assert t["branch"] == "HEAD"
        assert set(e.data(t)[1]) == {"app.py", "test_app.py"}
        denied = e.root / ("deny-" + admin.identity(e.cwd))
        denied.touch()
        assert not cloud.policy(e, lid) and not cloud.policy(e, parent)
        denied.unlink()
        (linked / ".git").write_text("gitdir: ../outside\n")
        assert not cloud.policy(e, lid)


@run
async def test_automatic_report_review(e):
    async def inspect(cfg, folder, prompt, sid, execute):
        assert cfg._static_read and "Fix add" in prompt and "done" in prompt
        assert "a-b" in (await execute({"tool": "read_file", "path": "app.py"}))["text"]
        return "s", {"summary": "ISSUES — app.py subtracts rather than adding."}, 100

    c, k = Fake("codex", inspect), Fake("kimi")
    configure(e, c, k)
    e.cfg.codex_supervision = True
    e.daemon = True
    t = await submit(
        e, provider="kimi", kind="analyze", role="researcher", paths=["app.py"]
    )
    assert sv.eligibility(t) == "PENDING"
    sv.tick(e)
    a = e.all()[0]
    assert workload_cost.source(a) == "ANALYSIS_REVIEW"
    assert a.get("advisory")
    await e.live[a["task_id"]]
    report = e.task(a["task_id"])
    assert report["status"] == "COMPLETED", report.get("reason")
    sv.tick(e)
    sv.tick(e)
    source = e.get(t["task_id"])
    assert sv.rating(source) == -1 and center.view(source)["assessment"] == "CODEX"
    assert not source.get("approval") and len(e.all()) == 2 and len(c.calls) == 1
    assert sv.rating(dict(source, summary="replacement")) is None
    assert sv.eligibility(dict(source, local_only=True)) == "LOCAL"
    assert sv.eligibility(dict(source, owner="codex")) == "SELF"
    assert (
        sv.eligibility(
            dict(source, attempts=[{"provider": "codex"}] + source["attempts"])
        )
        == "SELF"
    )
    assert sv.eligibility(dict(source, depends_on=["foreign"])) == "UNSUPPORTED"


@run
async def test_no_read_no_rating(e):
    async def fake(*args):
        return "s", {"summary": "USEFUL app.py answers all the criteria."}, 100

    c, k = Fake("codex", fake), Fake("kimi", fake)
    configure(e, c, k)
    e.daemon = e.cfg.codex_supervision = True
    t = await submit(
        e, provider="kimi", kind="research", role="researcher", paths=["app.py"]
    )
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    sv.tick(e)
    assert len(e.all()) == 1
    e.cfg.allowed_projects["demo"].providers = ["kimi", "codex"]
    sv.tick(e)
    a = e.all()[0]
    await e.live[a["task_id"]]
    sv.tick(e)
    assert e.get(a["task_id"])["status"] == "FAILED"
    assert sv.rating(e.get(t["task_id"])) is None
    assert len(c.calls) == 1 and len(e.all()) == 2
