"""Owner-controlled holdouts and disposable worker history, no provider calls."""

import json
from unittest.mock import patch

from worker import lab_backup, lab_periods, skill_evidence, skill_followup, skill_trial
from worker import lab_registry as reg

from .test_providers import Fake, configure
from .test_rag_reports import client, pair
from .test_skill_shadow import candidate, origin
from .test_skill_trial import HISTORY, PATH, request
from .test_static_read import delegate, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def baseline(e, c):
    source = await origin(e, c)
    sample = candidate(e, source)
    ready = await request(c, sample)
    done = await request(c, sample, ready)
    return source, done


async def observe(c, result, status=200):
    response = await c.post(
        PATH, json={"action": "evidence", "receipt": result["receipt"]}
    )
    assert response.status_code == status, response.text[:150]
    if status == 200:
        data = response.json()
        assert data["project"] == "demo" and data["receipt"] == result["receipt"]
        return data["observations"]


async def execute(e, provider="codex", category="testing"):
    async def work(cfg, folder, prompt, sid, cmd):
        for name in ["physics", "verify"] if category == "testing" else ["physics"]:
            await cmd({"tool": "read_skill", "name": name})
        for path in ("app.py", "test_app.py"):
            await cmd({"tool": "read_file", "path": path})
        return None, {"summary": "isolated private answer"}, 9

    configure(e, Fake("codex", work), Fake("kimi", work))
    t = await delegate(
        e, required_skills=["physics"], category=category, provider=provider
    )
    assert t["status"] == "COMPLETED", t.get("reason")
    return t


@host
@run
async def test_exact_operational_versions_and_holdout_metrics(e):
    paths = setup(e)
    async with client(e) as c:
        source, done = await baseline(e, c)
        assert done["can_compare"] and not source.get("can_compare")
        arms = done["metrics"]["arms"]
        assert arms["lexical"]["target"] == {"tp": 0, "fp": 0, "tn": 2, "fn": 2}
        assert arms["description"]["target"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
        empty = await observe(c, done)
        assert not empty["eligible"] and empty["catalog"] == "lexical"
        original = await execute(e)
        await execute(e, "kimi")
        await execute(e, category="source_analysis")
        first = await observe(c, done)
        assert first["eligible"] == 1 and first["arms"]["lexical"]["read"] == 1
        assert first["arms"]["description"]["assigned"] == 0
        version = paths["physics"].read_bytes()
        paths["physics"].write_bytes(
            version.replace(b"read fixture", "traction friction сцепление".encode())
        )
        await execute(e)
        with patch.object(skill_evidence, "MAX_ROWS", 2):
            both = await observe(c, done)
        assert both["catalog"] == "description" and both["eligible"] == 2
        assert (
            both["arms"]["description"]["read"] == both["arms"]["lexical"]["read"] == 1
        )
        paths["physics"].write_bytes(version)
        attempts = original["attempts"]
        attempts[0].pop("skills_v1")
        e.save(original)
        legacy = await observe(c, done)
        assert legacy["unknown"] == 1 and legacy["arms"]["lexical"]["read"] == 0
        assert not any(
            term in json.dumps(both)
            for term in (
                original["task_id"],
                "physics",
                "traction",
                "test_app.py",
                "private answer",
            )
        )
        assert lab_backup.verify(e) == 4


@host
@run
async def test_guards_limits_and_revocation(e):
    paths = setup(e)
    async with client(e) as c:
        source, done = await baseline(e, c)
        await observe(c, source, 409)
        await observe(c, {"receipt": "a" * 64}, 409)
        payload = {
            "action": "evidence",
            "receipt": done["receipt"],
            "sample": candidate(e, source),
        }
        assert (await c.post(PATH, json=payload)).status_code == 409
        await execute(e)
        with patch.object(lab_periods, "MAX_JOBS", 0):
            assert await observe(c, done) == {"status": "OVER_LIMIT"}
        with patch.object(lab_periods, "MAX_BYTES", 1024):
            assert await observe(c, done) == {"status": "OVER_LIMIT"}
        control = c.headers.pop("x-csrf")
        await observe(c, done, 403)
        c.headers["x-csrf"] = control
        before = paths["physics"].read_bytes()
        paths["physics"].write_bytes(before + b"\n")
        await observe(c, done, 409)
        paths["physics"].write_bytes(before)
        prior = skill_followup.monitor_history.offload

        async def change(*args):
            data = await prior(*args)
            e.cfg.allowed_projects["demo"].exclude.append("private")
            return data

        with patch.object(
            skill_followup.monitor_history, "offload", side_effect=change
        ):
            await observe(c, done, 409)
        e.cfg.allowed_projects["demo"].exclude.pop()
        assert (await observe(c, done))["eligible"] == 1
        await pair(e, c, "read")
        await observe(c, done, 403)


@host
@run
async def test_archive_exposure_and_lost_audit(e):
    setup(e)
    async with client(e) as c:
        source, done = await baseline(e, c)
        ns = reg.scope(e, "demo")
        plan, _, _ = skill_followup.skill_shadow.recorded(e, ns, source["receipt"])
        e.db.execute(
            "INSERT INTO lab_holdouts VALUES(?,?,?)",
            (ns, "skill-exposure:" + plan["id"], "exposed"),
        )
        await observe(c, done, 409)
        e.db.execute(
            "DELETE FROM lab_holdouts WHERE scope=? AND trial='exposed'", (ns,)
        )
        assert (await observe(c, done))["status"] == "OBSERVED"
        private, _, _ = skill_followup.skill_shadow.recorded(e, ns, done["receipt"])
        assert "observations" in private
        raw = (await c.post(PATH, json=HISTORY)).text
        assert not any(
            tag in raw for tag in private["observations"]["versions"].values()
        )
        lab_backup.restrict_restored(e, e)
        await observe(c, done, 409)
        assert not any(
            row.get("can_compare")
            for row in (await c.post(PATH, json=HISTORY)).json()["items"]
        )


@host
@run
async def test_tampered_parent_digest_and_out_of_scope_jobs(e):
    setup(e)
    async with client(e) as c:
        source, done = await baseline(e, c)
        t = await execute(e)
        saved = t["attempts"][0]
        for field in ("assigned_base", "profile_version", "provider"):
            prior = saved[field]
            saved[field] = {
                "assigned_base": "f" * 40,
                "profile_version": 99,
                "provider": "kimi",
            }[field]
            e.save(t)
            assert not (await observe(c, done))["eligible"]
            saved[field] = prior
        t["profile"]["codex_selected"]["physics"] = "a" * 64
        e.save(t)
        assert (await observe(c, done))["unknown"] == 1
        ns = reg.scope(e, "demo")
        plan, _, _ = skill_followup.skill_shadow.recorded(e, ns, source["receipt"])
        e.db.execute(
            "UPDATE lab_history SET digest=? WHERE scope=? AND kind=? AND id=?",
            ("a" * 64, ns, skill_trial.REPORT, plan["id"]),
        )
        await observe(c, done, 409)


@host
@run
async def test_refresh_preserves_assignment_not_new_results(e):
    from .test_file_view import commit
    from .test_system import fix, submit

    setup(e)
    async with client(e) as c:
        _, done = await baseline(e, c)
        configure(e, Fake("codex", fix))
        row = await submit(
            e,
            provider="codex",
            category="testing",
            paths=["app.py"],
            required_skills=["physics"],
        )
        assert row["status"] == "REVIEW_PENDING"
        assert (await observe(c, done))["arms"]["lexical"]["prepared"] == 1
        (e.cwd / "other.txt").write_text("independent change\n")
        commit(e.cwd)
        await e.refresh(row["task_id"])
        saved = e.task(row["task_id"])
        assert (
            saved["base_revision"]
            != saved["attempts"][0]["assigned_base"]
            == done["revision"]
        )
        data = await observe(c, done)
        assert data["arms"]["lexical"]["prepared"] == 1
        assert data["arms"]["lexical"]["integrated"] == 0


@host
@run
async def test_large_history_target_beyond_summary_cap(e):
    from .test_skill_evidence import applied, report

    setup(e)
    async with client(e) as c:
        _, done = await baseline(e, c)
        ledger = skill_evidence.Ledger(e, "demo")
        t = await execute(e)
        e.db.execute("DELETE FROM jobs WHERE id=?", (t["task_id"],))
        t["task_id"] = "f" * 32
        skill_evidence.begin(t, t["profile"]["codex_selected"])
        # Keep the actual inspection, with its normal prepared/served distinction.
        e.save(t)
        for n in range(129):
            row = applied(e, ledger)
            row["task_id"] = row["decision"]["task"] = f"{n:032x}"
            row["profile"]["codex_selected"]["verify"] = f"{n:064x}"
            skill_evidence.begin(row, row["profile"]["codex_selected"])
            e.db.execute(
                "INSERT INTO jobs VALUES (?,?,?)",
                (row["task_id"], "demo", json.dumps(row)),
            )
        summary = report(e)
        assert summary["omitted"] > 0 and all(
            r["name"] != "physics" for r in summary["rows"]
        )
        assert (await observe(c, done))["arms"]["lexical"]["read"] == 1
