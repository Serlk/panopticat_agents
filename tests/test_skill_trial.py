"""Owner-only comparison on synthetic labels, disposable catalogs and controlled vectors."""

import json
import time
from unittest.mock import patch

from worker import lab_artifacts, lab_backup, local_order, memory, trees
from worker import lab_registry as reg
from worker import skill_trial as trial
from worker.engine import Engine

from .test_rag_reports import client, pair
from .test_skill_graph import update
from .test_static_read import setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run
from .vector_browser import embedding

PATH = "/api/semantic/demo/skill-trial"
HISTORY = {"action": "history"}


def sample(e, npu=False):
    return {
        "revision": trees.head(e.cwd),
        "category": "testing",
        "agent": "codex",
        "k": 1,
        "npu": npu,
        "rights_verified": True,
        "consent": True,
        "independent": True,
        "cases": [
            {"query": q, "family": f"family-{i}", "expected": [name] if name else []}
            for i, (q, name) in enumerate(
                [
                    ("geometry", "geometry"),
                    ("pressure", "physics"),
                    ("queue", None),
                    ("socket", None),
                ]
            )
        ],
    }


async def request(c, s, ready=None):
    data = {"action": "register", "sample": s}
    if ready:
        data.update(action="run", receipt=ready["receipt"])
    r = await c.post(PATH, json=data)
    assert r.status_code == 200, r.text[:130]
    return r.json()["trial"]


def statuses(e):
    return [
        s
        for (s,) in e.db.execute(
            "SELECT status FROM lab_history WHERE kind=? ORDER BY seq", (trial.KIND,)
        )
    ]


async def encode(inputs):
    assert all(
        r["task"] in {"query", "document"}
        and "Use units" not in r["text"]
        and "worker-only" not in r["text"]
        for r in inputs
    )
    return [
        embedding(1, 0)
        if r["text"] == "pressure" or r["text"].startswith("physics ")
        else embedding(0, 1)
        if r["text"].startswith("geometry")
        else embedding(-1, -1)
        if r["task"] == "query"
        else embedding(0, 0)
        for r in inputs
    ]


@host
@run
async def test_trial_and_privacy(e):
    setup(e)
    update(e)
    async with client(e) as c:
        s = sample(e)
        assert (await c.post(PATH, json=HISTORY)).status_code == 401
        await pair(e, c, "read")
        assert (await c.post(PATH, json=HISTORY)).status_code == 403
        token = await pair(e, c, "control")
        assert (await c.post(PATH, json=HISTORY)).status_code == 403
        c.headers["x-csrf"] = token
        with patch.object(memory, "embed", side_effect=AssertionError):
            plan = await request(c, s)
            assert plan["status"] == "READY" and (await request(c, s)) == plan
            done = await request(c, s, plan)
            assert done == await request(c, s, plan)
        assert done["status"] == "RECORDED" and not e.all()
        assert statuses(e) == ["READY", "STARTED", "RECORDED"]
        arms = done["metrics"]["arms"]
        assert arms["policy"]["exact"] == 2
        assert arms["lexical"]["exact"] == 3 and arms["lexical"]["correct"] == 2
        assert (
            arms["lexical"]["mandatory_retained"] == 4
            and arms["lexical"]["expected"] == 3
        )
        assert arms["lexical"]["paired"] == {"gains": 1, "losses": 0, "ties": 3}
        assert arms["lexical"]["positive_root_metrics"]["mrr"] == 0.5
        assert (await c.post(PATH, json=HISTORY)).json()["items"] == [done]
        ns = reg.scope(e, "demo")
        assert lab_backup.verify(e) == 2
        for digest, body in e.db.execute(
            "SELECT digest,body FROM lab_objects WHERE scope=?", (ns,)
        ):
            all_text = reg.read(e.root, ns, digest).decode() + body + json.dumps(done)
            assert not any(
                word in all_text
                for word in ("geometry", "physics", "pressure", "Use units", "family-0")
            )
        assert len(lab_artifacts.timeline(e, "demo", time.time(), 10)) == 4
        e.cfg.allowed_projects["demo"].exclude.append("private")
        assert (await c.post(PATH, json=HISTORY)).json()["items"] == []
        assert not lab_artifacts.timeline(e, "demo", time.time(), 10)
        assert (
            await c.post(PATH, json={"action": "history", "sample": s})
        ).status_code == 409


@host
@run
async def test_hybrid_single_cold_batch(e):
    setup(e)
    e.cfg.local_order = True
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e, True)
        plan = await request(c, s)
        with patch.object(local_order, "present", return_value=False):
            r = await c.post(
                PATH, json={"action": "run", "sample": s, "receipt": plan["receipt"]}
            )
            assert r.status_code == 409 and statuses(e) == ["READY"]
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode) as model,
        ):
            done = await request(c, s, plan)
            assert (await request(c, s, plan)) == done and model.await_count == 1
        m = done["metrics"]
        assert m["batch_inputs"] == 8 and m["batch_ms"] >= 0
        assert m["arms"]["hybrid"]["exact"] == 4 and m["arms"]["lexical"]["exact"] == 3
        assert not getattr(e, "query_vectors", {}) and not e.all()


@host
@run
async def test_invalid_cohort_and_identity(e):
    paths = setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)
        cases = s["cases"]

        async def deny(data):
            r = await c.post(PATH, json={"action": "register", "sample": data})
            assert r.status_code == 409 and "pressure" not in r.text

        for key in ("independent", "rights_verified", "consent"):
            await deny(s | {key: False})
        for item in (
            {"query": "  PRESSURE  "},
            {"query": "a\nb"},
            {"family": "Family-1"},
            {"expected": ["worker-only"]},
            {"expected": ["verify"]},
            {"expected": ["geometry"] * 2},
            {"expected": []},
            {"query": " "},
            {"expected": ["kimi-reviewer"]},
        ):
            await deny(s | {"cases": [cases[0] | item, *cases[1:]]})
        await deny(s | {"revision": "0" * 40})
        await deny(s | {"cases": cases[:3]})
        assert statuses(e) == []
        plan = await request(c, s)
        for diff in (
            {"cases": cases[::-1]},
            {"k": 2},
            {"npu": True},
            {"category": "architecture"},
            {"cases": [cases[0] | {"expected": ["physics"]}, *cases[1:]]},
        ):
            await deny(s | diff)
        for field in ("family", "query"):
            fresh = [
                dict(q, query="new " + q["query"], family="a" + q["family"])
                for q in cases
            ]
            fresh[0][field] = cases[0][field].upper()
            await deny(s | {"cases": fresh})
        payload = {"action": "run", "sample": s, "receipt": "e" * 64}
        assert (await c.post(PATH, json=payload)).status_code == 409
        f = paths["physics"]
        f.write_text(f.read_text().replace("Use units", "Use units".upper()))
        assert (
            await c.post(PATH, json=payload | {"receipt": plan["receipt"]})
        ).status_code == 409
        assert statuses(e) == ["READY"] and not e.all()


@host
@run
async def test_interruption_and_catalog_race(e):
    import asyncio

    files = setup(e)
    e.cfg.local_order = True
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e, True)
        plan = await request(c, s)
        sent = asyncio.Event()
        resume = asyncio.Event()

        async def during(rows):
            sent.set()
            await resume.wait()
            return await encode(rows)

        data = {"action": "run", "sample": s, "receipt": plan["receipt"]}
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=during) as mocked,
        ):
            first = asyncio.create_task(c.post(PATH, json=data))
            await asyncio.wait_for(sent.wait(), 5)
            assert statuses(e) == ["READY", "STARTED"]
            assert (await c.post(PATH, json=data)).status_code == 409
            path = files["geometry"]
            before = path.read_text()
            path.write_text(before.replace("Use units", "New units"))
            resume.set()
            assert (await first).status_code == 409
            assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
            path.write_text(before)
            assert (await request(c, s, plan))["status"] == "INTERRUPTED"
            assert mocked.await_count == 1 and not e.all()
            assert lab_backup.verify(e) == 1


@host
@run
async def test_crash_historical_and_backup_before_plan(e):
    import tempfile
    from pathlib import Path

    from worker import lab_trials

    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)
        with tempfile.TemporaryDirectory() as tmp:
            earlier = Engine(
                e.cfg.model_copy(update={"workspace_root": str(Path(tmp) / "earlier")}),
                e.cwd,
            )
            e.db.backup(earlier.db)
            ready = await request(c, s)
            ns = reg.scope(e, "demo")
            key = e.db.execute(
                "SELECT id FROM lab_objects WHERE kind=?", (trial.KIND,)
            ).fetchone()[0]
            with e.transaction():
                _, obj = trial.load(e, ns, key)
                lab_trials.transition(e, "demo", ns, trial.KIND, obj, "STARTED")
            restarted = Engine(e.cfg, e.cwd)
            async with client(restarted) as other:
                other.headers["x-csrf"] = await pair(restarted, other, "control")
                assert (await request(other, s, ready))["status"] == "INTERRUPTED"
            restarted.db.close()
            lab_backup.restrict_restored(e, earlier)
            async with client(earlier) as back:
                back.headers["x-csrf"] = await pair(earlier, back, "control")
                assert (
                    await back.post(PATH, json={"action": "register", "sample": s})
                ).status_code == 409
                assert not statuses(earlier)
            earlier.db.close()
        lab_backup.restrict_restored(e, e)
        assert (await request(c, s, ready))["status"] == "HISTORICAL"


@host
@run
async def test_tampering_and_report_restore(e):
    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)
        plan = await request(c, s)
        done = await request(c, s, plan)
        lab_backup.restrict_restored(e, e)
        assert (await c.post(PATH, json=HISTORY)).json()["items"] == [
            done | {"status": "HISTORICAL"}
        ]
        ns = reg.scope(e, "demo")
        digest = e.db.execute(
            "SELECT digest FROM lab_objects WHERE kind=?", (trial.REPORT,)
        ).fetchone()[0]
        path = reg.path_for(e.root, ns, digest)
        raw = path.read_bytes()
        path.write_bytes(b"{}")
        assert (await c.post(PATH, json=HISTORY)).status_code == 409
        path.write_bytes(raw)
        e.db.execute(
            "DELETE FROM lab_history WHERE status='STARTED' AND kind=?", (trial.KIND,)
        )
        assert (await c.post(PATH, json=HISTORY)).status_code == 409


def test_shortlist_miss_and_aggregate_boundaries(e):
    from worker import context, profiles

    setup(e)
    p = profiles.stored(e, "demo")[1]
    index = context.catalog(e, p)
    fixed = index.bundle("testing", ["verify"], "codex")
    s = trial.Sample.model_validate(sample(e))
    cases = trial.cases_for(e, "demo", s, index, fixed)
    isolated = [case._replace(rows=[]) for case in cases]
    stats = trial.assess(isolated, index, fixed, {})
    assert stats["lexical"]["missed_shortlist"] == 2
    assert stats["lexical"]["precision"] is None
    assert stats["lexical"]["false_controls"] == 0
    assert stats["lexical"]["positive_root_metrics"]["recall_at_k"] == 0


@host
@run
async def test_exploration_before_and_after_reservation(e):
    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)

        async def explore(q):
            r = await c.post(
                "/api/semantic/demo", json={"action": "skills", "query": q}
            )
            assert r.status_code == 200 and r.json()["advisory_only"]

        await explore("  PRESSURE ")
        assert not e.db.execute("SELECT 1 FROM lab_holdouts").fetchone()
        assert (
            await c.post(PATH, json={"action": "register", "sample": s})
        ).status_code == 409
        s["cases"][1]["query"] = "new pressure"
        ready = await request(c, s)
        await explore(" NEW   PRESSURE ")
        new = Engine(e.cfg, e.cwd)
        async with client(new) as other:
            other.headers["x-csrf"] = await pair(new, other, "control")
            assert (await request(other, s, ready))["status"] == "EXPOSED"
            assert (await other.post(PATH, json=HISTORY)).json()["items"][0][
                "status"
            ] == "EXPOSED"
        new.db.close()
        assert statuses(e) == ["READY"] and lab_backup.verify(e) == 1


@host
@run
async def test_presend_revision_and_pause(e):
    from worker import lab_workloads

    from .test_file_view import commit

    setup(e)
    e.cfg.local_order = True
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        for reason in ("head", "pause"):
            s = sample(e, True)
            for case in s["cases"]:
                case["query"] = reason + " " + case["query"]
                case["family"] = reason + case["family"]
            ready = await request(c, s)
            entered = []

            async def between(rows, reason=reason, entered=entered):
                if reason == "head":
                    (e.cwd / "app.py").write_text("print(3)")
                    commit(e.cwd)
                else:
                    e.db.execute(
                        "UPDATE options SET config=json_set(config,'$.paused',1)"
                    )
                entered.append("connected")
                lab_workloads.DEVICE.get()["before_send"]()
                entered.append("sent")
                return await encode(rows)

            with (
                patch.object(local_order, "present", return_value=True),
                patch.object(memory, "embed", side_effect=between),
            ):
                r = await c.post(
                    PATH,
                    json={"action": "run", "sample": s, "receipt": ready["receipt"]},
                )
            assert entered == ["connected"] and r.status_code == 409
            assert statuses(e)[-1] == "INTERRUPTED"


@host
@run
async def test_request_ceiling_includes_receipt(e):
    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)

        def cohort(n):
            return s | {
                "cases": [
                    {
                        "family": str(i),
                        "query": str(i) + "я" * n,
                        "expected": ["geometry"] if i < 2 else [],
                    }
                    for i in range(20)
                ]
            }

        assert (
            await c.post(PATH, json={"action": "register", "sample": cohort(230)})
        ).status_code == 413
        for n in range(145, 190):
            data = cohort(n)
            r = c.build_request(
                "POST", PATH, json={"action": "register", "sample": data}
            )
            if 8150 < len(r.content) <= 8192:
                assert (await c.send(r)).status_code == 409
                break
        else:
            raise AssertionError("boundary fixture")
        assert not statuses(e)
        good = cohort(145)
        plan = await request(c, good)
        assert (await request(c, good, plan))["status"] == "RECORDED"


@host
@run
async def test_scope_and_controls_on_kimi(e):
    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e) | {"agent": "kimi"}
        for label in (
            "client-only",
            "write-tests",
            "review-feedback",
            "kimi-orchestrator",
        ):
            s["cases"][0]["expected"] = [label]
            assert (
                await c.post(PATH, json={"action": "register", "sample": s})
            ).status_code == 409
        s["cases"][0]["expected"] = ["worker-only"]
        s["cases"][3]["query"] = "worker-only"
        plan = await request(c, s)
        report = await request(c, s, plan)
        assert report["metrics"]["arms"]["lexical"]["false_controls"] == 1
        assert report["metrics"]["arms"]["policy"]["mandatory_retained"] == 16
        assert report["metrics"]["arms"]["lexical"]["paired"]["losses"] == 1
        assert not e.all()


@host
@run
async def test_real_shortlist_limit_with_distractors(e):
    from .test_profiles import put

    distractors = [f"decoy-{i}" for i in range(25)]
    names = [*distractors, "buried"]
    for name in names:
        path = e.root / "profile-skills/projects/demo/shared" / name
        path.mkdir(mode=0o700, parents=True)
        (path / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Review fixture\n---\nLocal reference."
        )
    put(e, text="[skills]\nshared=" + json.dumps(names))
    s = sample(e)
    s["cases"][0].update(query="unseen terms", expected=["buried"])
    s["cases"][1].update(query="buried", expected=["buried"])
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        result = await request(c, s, await request(c, s))
        arm = result["metrics"]["arms"]["lexical"]
        assert arm["missed_shortlist"] == 1 and arm["correct"] == 1
        assert arm["expected"] == 2 and arm["recall"] == 0.5
        assert arm["precision"] == 1 and arm["exact"] == 3
        assert 0 < arm["exact_95"][0] < 0.75 < arm["exact_95"][1] <= 1


@host
@run
async def test_malformed_vectors_cannot_be_scored_as_text(e):
    setup(e)
    e.cfg.local_order = True
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e, True)
        plan = await request(c, s)
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", return_value=[b"bad"] * 8),
        ):
            assert (
                await c.post(
                    PATH,
                    json={"action": "run", "sample": s, "receipt": plan["receipt"]},
                )
            ).status_code == 409
            assert statuses(e) == ["READY", "STARTED", "INTERRUPTED"]
            assert "metrics" not in await request(c, s, plan)


@host
@run
async def test_reservation_during_interactive_lookup(e):
    setup(e)
    owner = Engine(e.cfg, e.cwd)
    try:
        async with client(e) as c, client(owner) as other:
            c.headers["x-csrf"] = await pair(e, c, "control")
            other.headers["x-csrf"] = await pair(owner, other, "control")
            s = sample(e)
            validate = trial.atlas.validate
            reserved = []

            async def during(engine, *args, **kwargs):
                await validate(engine, *args, **kwargs)
                if engine is e and getattr(e, "skill_explored", None) and not reserved:
                    reserved.append(await request(other, s))

            with patch.object(trial.atlas, "validate", side_effect=during):
                r = await c.post(
                    "/api/semantic/demo", json={"action": "skills", "query": "geometry"}
                )
            assert r.status_code == 200 and r.json()["advisory_only"]
            assert len(e.skill_explored) == 1
            assert reserved[0]["status"] == "READY"
            assert (await request(other, s, reserved[0]))["status"] == "EXPOSED"
            assert statuses(e) == ["READY"]
    finally:
        owner.db.close()


@host
@run
async def test_disabled_device_does_not_consume_cohort(e):
    setup(e)
    e.cfg.local_order = False
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e, True)
        r = await c.post(PATH, json={"action": "register", "sample": s})
        assert r.status_code == 409 and not statuses(e)
        assert not e.db.execute("SELECT 1 FROM lab_holdouts").fetchone()
        s["npu"] = False
        assert (await request(c, s))["status"] == "READY"


def large_catalog(e):
    from .test_profiles import put

    names = [f"module{i:03d}" for i in range(26)]
    for name in names:
        path = e.root / "profile-skills/projects/demo/shared" / name
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        skill = path / "SKILL.md"
        skill.write_text(
            f"---\nname: {name}\ndescription: geometry review\n---\nDo not transmit fixture."
        )
        skill.chmod(0o600)
    conflicts = json.dumps(names[1:25])
    put(
        e,
        text="[skills]\nshared="
        + json.dumps(names)
        + '\n[routing.testing]\nrequired_skills=["module000"]\n[skill_policy.conflicts]\nmodule000='
        + conflicts,
    )


@host
@run
async def test_catalog_reclaims_conflicts_without_expanding_device_batch(e):
    large_catalog(e)
    e.cfg.local_order = True
    s = sample(e, True)
    s["cases"][0].update(query="geometry", expected=["module025"])
    s["cases"][1].update(query="review", expected=["module025"])
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=encode) as model,
        ):
            result = await request(c, s, await request(c, s))
        assert model.await_count == 1
        batch = model.await_args.args[0]
        assert len(batch) == 28
        assert not any(
            "module025" in row["text"] or "Do not transmit" in row["text"]
            for row in batch
        )
        m = result["metrics"]
        assert m["eligible_rows"] == 26
        arms = m["arms"]
        assert arms["lexical"]["missed_shortlist"] == 2
        assert arms["lexical"]["correct"] == arms["hybrid"]["correct"] == 0
        for arm in ("catalog", "expanded"):
            assert arms[arm]["mandatory_retained"] == 4
            assert arms[arm]["missed_shortlist"] == 0
            assert arms[arm]["correct"] == 2 and arms[arm]["exact"] == 4
            assert arms[arm]["paired"] == {"gains": 2, "losses": 0, "ties": 2}
            assert arms[arm]["reference"] == "lexical"
        assert arms["hybrid"]["reference"] == "lexical"
        assert arms["hybrid"]["paired"] == {"gains": 0, "losses": 0, "ties": 4}
        assert "module025" not in json.dumps(m)


@host
@run
async def test_panel_full_text_checks_scope_and_never_uses_device(e):
    setup(e)
    e.cfg.local_order = True
    update(
        e,
        '[routing.security_review]\nallowed_agents=["codex"]\npreferred_agent="codex"\nrisk_level="critical"\n[skill_policy]\nforbidden=["physics"]',
    )
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        path = "/api/semantic/demo"
        args = {"action": "skills", "query": "geometry", "full_catalog": True}
        with (
            patch.object(memory, "cached_embed", side_effect=AssertionError),
            patch.object(local_order, "present", side_effect=AssertionError),
        ):
            r = await c.post(path, json=args)
            assert r.status_code == 200
            d = r.json()
            assert d["mode"] == "FULL_TEXT" and d["advisory_only"]
            assert d["examined"] == 3 and d["recommendations"][0]["exact_id"]
            assert d["recommendations"][0]["cosine"] is None
            for q in ["worker-only", "physics"]:
                no = await c.post(path, json=args | {"query": q})
                assert no.status_code == 200 and q not in no.text
            for fields in [
                {"action": "tasks"},
                {"agent": "kimi", "category": "security_review"},
            ]:
                assert (await c.post(path, json=args | fields)).status_code == 409
            assert not e.all() and not getattr(e, "query_vectors", {})


def test_full_catalog_ties_use_rarity_then_stable_name_and_surface_losses():
    from worker import profiles, semantic, skill_graph

    entries = {"alpha": "common", "bravo": "unique", "cello": "common"}
    index = skill_graph.Catalog(
        profiles.SkillPolicy(),
        {
            name: skill_graph.Entry("shared", "0" * 64, 32, desc)
            for name, desc in entries.items()
        },
        {name: "shared" for name in entries},
    )
    fixed = index.bundle("testing", [], "codex")
    req = semantic.Inspect(action="skills", query="common unique", limit=1)
    rows = [
        {"skill": k, "scope": "shared", "text": k + " " + v} for k, v in entries.items()
    ]
    for ordered in [rows, rows[::-1]]:
        catalog = semantic.Lexicon(ordered, full=True)
        pool, lex = catalog.shortlist(req.query)
        selected, _ = semantic.rank(
            req, pool, lex, {}, {}, fixed, index, catalog=catalog
        )
        assert selected[0]["name"] == "bravo" and selected[0]["rarity"] > 0
        query = req.model_copy(update={"query": "common"})
        pool, lex = catalog.shortlist(query.query)
        selected, _ = semantic.rank(
            query, pool, lex, {}, {}, fixed, index, catalog=catalog
        )
        assert selected[0]["name"] == "alpha"
        if ordered[0]["skill"] == "cello":
            expected = {"cello"}
            stats = trial.assess(
                [trial.PreparedCase(query, pool, lex, expected, expected, catalog)],
                index,
                fixed,
                {},
            )
            assert (
                stats["expanded"]["exact"] == 1
                and stats["catalog"]["paired"]["losses"] == 1
            )


def test_catalog_exact_id_outranks_shorter_mentions_and_rejects_oversize():
    import pytest

    from worker import profiles, semantic, skill_graph

    rows = [
        {"skill": k, "scope": "shared", "text": text}
        for k, text in [
            ("other", "other geometry"),
            (
                "geometry",
                "geometry review materials rendering triangles normals surfaces",
            ),
        ]
    ]
    index = skill_graph.Catalog(
        profiles.SkillPolicy(),
        {r["skill"]: skill_graph.Entry("shared", "0" * 64, 32, "") for r in rows},
        {r["skill"]: "shared" for r in rows},
    )
    fixed = index.bundle("testing", [], "codex")
    catalog = semantic.Lexicon(rows, full=True)
    req = semantic.Inspect(action="skills", query="geometry", limit=1)
    pool, lex = catalog.shortlist(req.query)
    assert lex(pool[0]) > lex(pool[1])
    selected, _ = semantic.rank(req, pool, lex, {}, {}, fixed, index, catalog=catalog)
    assert selected[0]["name"] == "geometry" and selected[0]["exact_id"]
    with pytest.raises(ValueError):
        semantic.Lexicon(rows * 129, full=True)


@host
@run
async def test_method_change_preserves_results_and_reservations(e):
    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)
        first = await request(c, s, await request(c, s))
        for case in s["cases"]:
            case["query"] += " two"
            case["family"] += "-two"
        ready = await request(c, s)
        with patch.object(trial.rag_trial, "methodology", return_value="d" * 64):
            history = (await c.post(PATH, json=HISTORY)).json()["items"]
            assert first in history
            assert ready | {"status": "STALE_METHOD"} in history
            for action, fields in [
                ("run", {"receipt": ready["receipt"]}),
                ("register", {}),
            ]:
                r = await c.post(PATH, json={"action": action, "sample": s, **fields})
                assert r.status_code == 409
            assert statuses(e) == ["READY", "STARTED", "RECORDED", "READY"]
        assert ready in (await c.post(PATH, json=HISTORY)).json()["items"]
        assert lab_backup.verify(e) == 3


@host
@run
async def test_interactive_catalog_skips_conflicts_and_marks_holdout(e):
    large_catalog(e)
    s = sample(e)
    s["cases"][0].update(query="geometry", expected=["module025"])
    s["cases"][1].update(query="review", expected=["module025"])
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        ready = await request(c, s)
        args = {
            "action": "skills",
            "query": "geometry",
            "category": "testing",
            "limit": 1,
        }
        regular = await c.post("/api/semantic/demo", json=args)
        assert (
            regular.json()["examined"] == 24 and not regular.json()["recommendations"]
        )
        r = await c.post(
            "/api/semantic/demo", json=args | {"query": "review", "full_catalog": True}
        )
        data = r.json()
        assert data["mode"] == "FULL_TEXT" and data["examined"] == 26
        assert data["recommendations"][0]["name"] == "module025"
        assert data["policy_selected"] == ["module000"]
        assert data["skill_selection"]["excluded_count"] == 24
        assert len(data["skill_selection"]["excluded"]) == 24
        assert (await request(c, s, ready))["status"] == "EXPOSED"


@host
@run
async def test_large_catalog_keeps_top24_experiment_without_truncated_full_results(e):
    setup(e)
    with patch.object(trial.semantic, "FULL_CATALOG_LIMIT", 3):
        async with client(e) as c:
            c.headers["x-csrf"] = await pair(e, c, "control")
            s = sample(e)
            r = await request(c, s, await request(c, s))
            assert r["metrics"]["eligible_rows"] == 4
            assert r["metrics"]["strategy"] == "top24-only"
            assert set(r["metrics"]["arms"]) == {"policy", "lexical"}
            preview = {"action": "skills", "query": "triangle", "full_catalog": True}
            assert (await c.post("/api/semantic/demo", json=preview)).status_code == 409
            assert (
                await c.post(
                    "/api/semantic/demo", json=preview | {"full_catalog": False}
                )
            ).status_code == 200
