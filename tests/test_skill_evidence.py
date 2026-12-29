"""Private temporary Git repositories, actual worker lifecycle, controlled providers."""

from copy import deepcopy
from unittest.mock import patch

from worker import lab_metrics, providers, runtime, supervision
from worker import skill_evidence as evidence

from .test_lab_metrics import task
from .test_providers import Fake, configure
from .test_static_read import delegate, inspect, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import fix, host, pages, run, submit


def report(e):
    ledger = evidence.Ledger(e, "demo")
    lab_metrics.cohorts(e, "demo", skills=ledger)
    return ledger.result()


@run
async def test_read_twice_one_observation_and_no_inferred_application(e):
    setup(e)

    async def work(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_skill", "name": "verify"})
        return await inspect(cfg, folder, prompt, sid, execute)

    configure(e, Fake("codex", work))
    t = await delegate(e)
    assert t["status"] == "COMPLETED"
    supervision.rate(e, t["task_id"], supervision.stamp(t), 1)
    data = report(e)
    assert (data["attempts"], data["assigned"], data["read"], data["positive"]) == (
        1,
        1,
        1,
        0,
    )
    assert sorted(x["name"] for x in data["rows"]) == ["geometry", "verify"]
    assert all(
        x["read"] == 1 and not x["prepared"] and x["version"] for x in data["rows"]
    )
    assert "Use units" not in repr(data) and t["task_id"] not in repr(data)
    assert "skills_v1" not in repr(providers.checkpoint(t))
    ledger = evidence.Ledger(e, "demo")
    ledger.capture(t, t["attempts"])
    e.cfg.allowed_projects["demo"].exclude = ["app.py"]
    assert ledger.result() is None and not report(e)["rows"]


@run
async def test_prompt_and_legacy_no_reconstructed_version(e):
    setup(e)
    configure(e, Fake("codex"))
    t = await delegate(e, static_read=False, required_skills=["client-only"])
    assert t["status"] == "COMPLETED"
    data = report(e)
    assert (data["read"], data["prepared"]) == (0, 1)
    assert all(x["version"] and x["prepared"] == 1 for x in data["rows"])
    t["attempts"][0].pop("skills_v1")
    e.save(t)
    assert all(x["version"] is None for x in report(e)["rows"])
    t["attempts"] = []
    e.save(t)
    assert report(e)["attempts"] == 0


@run
async def test_kimi_copies_independent_report_and_tamper(e):
    setup(e)

    async def work(cfg, folder, prompt, sid, execute):
        with (
            patch.object(runtime, "managed", return_value=""),
            patch.object(runtime, "KHOME", e.root / "fake"),
        ):
            args = runtime.carrier(cfg, folder, e.root / "w", sid)
        assert "/skills/geometry/SKILL.md" in args
        return "s", {"summary": "done"}, 10

    async def peer(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_file", "path": "app.py"})
        return "s", {"summary": "ISSUES — app.py subtracts rather than adding."}, 100

    configure(e, Fake("codex", peer), Fake("kimi", work))
    e.providers.adapters["kimi"].models = lambda cfg: cfg.model_preferences
    e.cfg.codex_supervision = True
    e.daemon = True
    t = await submit(
        e,
        provider="kimi",
        kind="analyze",
        role="researcher",
        paths=["app.py"],
        required_skills=["geometry"],
    )
    assert t["status"] == "COMPLETED", t.get("reason")
    assert report(e)["prepared"] == 1
    supervision.tick(e)
    review = e.all()[0]
    await e.live[review["task_id"]]
    supervision.tick(e)
    source = e.get(t["task_id"])
    assert supervision.rating(source) == -1
    data = report(e)
    assert (data["attempts"], data["read"], data["issues"]) == (1, 0, 1)
    with patch.object(evidence, "MAX_REVIEWS", 0):
        limited = report(e)
        assert not limited["issues"] and limited["limited"] == 1
    assert not source.get("approval")
    r = e.get(review["task_id"])
    for bad in (
        dict(r, history_policy="changed"),
        dict(r, repository_id="other"),
        dict(r, advisory=r["advisory"] | {"digest": "f" * 64}),
    ):
        e.save(bad)
        assert not report(e)["issues"]
    e.save(r)
    assert report(e)["issues"] == 1
    with patch(
        "worker.engine.time.time",
        return_value=source["updated"] + 86400 * (e.cfg.workspace_retention + 2),
    ):
        e.cleanup(source["task_id"])
        e.cleanup(r["task_id"])
    assert report(e)["issues"] == 1
    source = e.get(t["task_id"])
    source["assessment_v1"] = "0" * 64
    e.save(source)
    assert not report(e)["issues"]


@run
async def test_partial_read_and_failover_count_each_provider(e):
    setup(e)

    async def fail(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_skill", "name": "verify"})
        raise runtime.Failure("quota")

    configure(e, Fake("codex", inspect), Fake("kimi", fail))
    t = await delegate(e, provider="kimi")
    assert t["status"] == "COMPLETED"
    result = report(e)
    assert result["multiple"] == result["read"] == 2
    assert {x["provider"] for x in result["rows"] if x["read"]} == {"codex", "kimi"}
    assert not result["positive"] and not result["integrated"]
    assert "skills_v1" not in e.providers.adapters["codex"].calls[0][0]


def applied(e, ledger):
    t = task(
        e,
        2,
        history_binding=ledger.pin[1],
        history_policy=ledger.pin[2],
        repository_id=ledger.repo,
        profile={"version": 1, "codex_selected": {"verify": "a" * 64}},
    )
    t["reviewed"] = t["result_revision"]
    t["decision"]["repository"] = ledger.repo
    t["attempts"][0].update(
        assigned_base=t["base_revision"],
        profile_version=1,
        inspection={
            "selected": ["verify"],
            "prompt_skills": ["verify"],
            "static_read": False,
            "skills_read": [],
        },
    )
    evidence.begin(t, t["profile"]["codex_selected"])
    return t


def test_revisions_policy_and_crossover(e):
    setup(e)
    ledger = evidence.Ledger(e, "demo")
    t = applied(e, ledger)
    ledger.capture(t, t["attempts"])
    assert ledger.result()["integrated"] == 1
    for changes in (
        {"approval": None},
        {"reviewed": None},
        {"rollback": "reverted"},
        {"iterations": 1},
        {"client_edit": True},
        {"profile": {"version": 1, "codex_selected": {"verify": "b" * 64}}},
        {"decision": t["decision"] | {"reviewer": "codex"}},
        {"tests": [{"revision": "a" * 64, "at": 19, "exit": 0}]},
    ):
        cur = evidence.Ledger(e, "demo")
        cur.capture(t | changes, t["attempts"])
        assert cur.result()["integrated"] == 0
    for changes in (
        {"project": "other"},
        {"history_binding": "b"},
        {"repository_id": "other"},
        {"shared_scope": True, "scope_policy": "other"},
    ):
        cur = evidence.Ledger(e, "demo")
        cur.capture(t | changes, t["attempts"])
        assert cur.result()["attempts"] == 0


def test_late_shadow_unsupported_and_no_leak(e):
    setup(e)
    ledger = evidence.Ledger(e, "demo")
    t = applied(e, ledger)
    result = {"recommendations": [{"name": "never-persist-this"}]}
    evidence.shadow(deepcopy(t), t, result)
    live = t | {"status": "RUNNING"}
    old = deepcopy(live)
    old["attempts"][0]["at"] -= 1
    evidence.shadow(old, live, result)
    assert "suggestions" not in live["attempts"][0]["skills_v1"]
    evidence.shadow(deepcopy(live), live, result)
    assert "never-persist" not in repr(t)
    ledger.capture(t, t["attempts"])
    assert ledger.result()["suggestions"] == ledger.result()["shadow"] == 1
    t["attempts"][0].pop("inspection")
    t["attempts"][0].pop("skills_v1")
    ledger.capture(t, t["attempts"])
    assert ledger.result()["unknown"] == 1


@host
@run
async def test_real_gate_required_before_credit_and_rollback(e):
    e.register(e.cwd, "demo")

    async def work(cfg, folder, prompt, sid, execute):
        with (
            patch.object(runtime, "managed", return_value=""),
            patch.object(runtime, "KHOME", e.root / "fake"),
        ):
            runtime.carrier(cfg, folder, e.root / "w", sid)
        return await fix(cfg, folder, prompt, sid, execute)

    with patch.object(runtime, "invoke", work):
        t = await submit(e)
    assert t["status"] == "REVIEW_PENDING"
    key, rev = t["task_id"], t["result_revision"]
    assert report(e)["prepared"] == 1
    assert (await e.test(key))["exit"] == 0
    pages(e, key)
    e.approve(key, rev, "Independently checked addition in disposable test")
    assert report(e)["integrated"] == 0
    e.apply(key, rev)
    data = report(e)
    assert data["integrated"] == 1
    assert sum(x["integrated"] for x in data["rows"]) > 1
    e.apply(key, rev, rollback=True)
    assert report(e)["integrated"] == 0


@run
async def test_shadow_saved_with_attempt_only(e):
    from worker import local_order, memory

    from .test_memory import vector
    from .test_preflight import opt_in
    from .test_shadow_links import launch

    opt_in(e)

    async def wait(*args):
        await e.semantic_shadows["demo"]
        return "s", {"summary": "inspected"}, 1

    async def device(inputs):
        return [vector()] * len(inputs)

    e.providers.adapters["kimi"].action = wait
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=device),
    ):
        t = await launch(e, "inspect engine")
    assert t["status"] == "COMPLETED"
    data = report(e)
    assert data["shadow"] == 1
    assert data["suggestions"] == t["attempts"][0]["skills_v1"]["suggestions"]
    assert data["prepared"] == data["read"] == 0


def test_response_budget_keeps_attempt_totals(e):
    setup(e)
    ledger = evidence.Ledger(e, "demo")
    for n in range(evidence.MAX_ROWS + 3):
        t = applied(e, ledger)
        t["task_id"] = t["decision"]["task"] = f"{n:032x}"
        selected = t["profile"]["codex_selected"]
        selected["verify"] = f"{n:064x}"
        evidence.begin(t, selected)
        ledger.capture(t, t["attempts"])
    data = ledger.result()
    assert data["assigned"] == data["integrated"] == evidence.MAX_ROWS + 3
    assert len({r["version"] for r in data["rows"]}) == evidence.MAX_ROWS
    assert data["omitted"] == 3 and len(data["rows"]) == evidence.MAX_ROWS


def test_replace_does_not_change_bounded_version_sample(e):
    from .test_lab_metrics import put

    setup(e)
    ledger = evidence.Ledger(e, "demo")

    def record(n):
        t = applied(e, ledger)
        t["task_id"] = t["decision"]["task"] = f"{n:032x}"
        selected = t["profile"]["codex_selected"]
        selected["verify"] = f"{n:064x}"
        evidence.begin(t, selected)
        return t

    put(e, *[record(i) for i in reversed(range(evidence.MAX_ROWS + 1))])
    before = report(e)
    assert before["omitted"] == 1
    e.db.execute(
        "INSERT OR REPLACE INTO jobs SELECT * FROM jobs WHERE id=?", ("0" * 32,)
    )
    assert before == report(e)
    assert "0" * 64 in {r["version"] for r in before["rows"]}
