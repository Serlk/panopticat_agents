"""Event-time observations on private Git and WAL fixtures. No subscription calls."""

import json
from unittest.mock import patch

from worker import center, experience, lab_replay, runtime

from .test_decision_rename import rename
from .test_monitor_history import paired
from .test_profiles import add, put
from .test_providers import Fake, configure
from .test_static_read import delegate, inspect, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def handoff(e):
    setup(e)

    async def quota(cfg, folder, prompt, sid, execute):
        await execute({"tool": "read_skill", "name": "verify"})
        raise runtime.Failure("quota")

    first, second = Fake("kimi", quota), Fake("codex", inspect)
    first.models = lambda cfg: ["test-first"]
    second.models = lambda cfg: ["test-second"]
    configure(e, second, first)
    task = await delegate(e, provider="kimi")
    assert task["status"] == "COMPLETED" and len(task["attempts"]) == 2
    return task


async def timeline(e, pid, cursor=None, limit=80):
    token = lab_replay.resume(cursor, None)
    page = await experience.async_snapshot(
        e, pid, before=token.get("before"), limit=limit, replay=token
    )
    return page


def observations(page):
    return [
        row
        for row in reversed(page["timeline"])
        if row["event"] in ("PROVIDER_ASSIGNED", "FALLBACK_ACTIVATED") or "skill" in row
    ]


@run
async def test_two_assignments_three_reads_after_rename_and_id_reuse(e):
    task = await handoff(e)
    before = await timeline(e, "demo")
    original = observations(before)
    assert len(original) == 6
    rename(e, "demo", "next")
    rename(e, "next", "current")
    add(e, "demo")
    put(e, "demo", text="priority=1")
    assert not observations(await timeline(e, "demo"))
    page = await timeline(e, "current")
    rows = observations(page)
    assert [r["id"] for r in rows] == [r["id"] for r in original]
    assert [r["provider"] for r in rows] == [
        "kimi",
        "kimi",
        "codex",
        "codex",
        "codex",
        "codex",
    ]
    assert rows[2]["previous_provider"] == "kimi"
    assert [row["skill"] for row in rows if "skill" in row] == [
        "verify",
        "geometry",
        "verify",
    ]
    for row in rows:
        number = 1 if row["provider"] == "kimi" else 2
        attempt = task["attempts"][number - 1]
        assert row["attempt"] == number
        assert row["assigned_model"] == ("test-first" if number == 1 else "test-second")
        assert row["profile_version"] == attempt["profile_version"]
        assert row["base_revision"] == attempt["assigned_base"]
        if "skill" in row:
            hashes = task["profile"]["selected" if number == 1 else "codex_selected"]
            assert row["digest"] == hashes[row["skill"]]
    shown = [r for r in page["timeline"] if r.get("task_id") == task["task_id"]]
    assert all(not r.get("output") and not r.get("restorable") for r in shown)
    assert [r["delivery"] for r in reversed(shown) if "delivery" in r] == [
        "PREPARED",
        "MAY_HAVE_SENT",
        "REFUSED",
        "PREPARED",
        "MAY_HAVE_SENT",
        "RECEIVED",
        "RETURNED",
    ]
    assert all(
        w not in json.dumps(page)
        for w in (
            "task-report",
            "worker-only",
            "Use units",
            str(e.cwd),
            "Read the two inputs",
        )
    )
    assert not any("replay" in r["sanitized_payload"] for r in e.events())
    past = await timeline(e, "current", rows[1]["event_cursor"])
    assert [r["id"] for r in observations(past)] == [r["id"] for r in rows[:2]]
    assert "test-second" not in json.dumps(past)
    assert not observations(experience.snapshot(e, "current"))
    async with paired(e, center.app_for(e), "read") as viewer:
        assert (await viewer.get("/api/lab/current/experience")).status_code == 403
    async with paired(e, center.app_for(e), "control") as c:
        response = await c.get("/api/lab/current/experience")
        assert response.status_code == 200 and len(observations(response.json())) == 6
        assert (
            await c.get(
                "/api/lab/current/experience", params={"cursor": before["page_cursor"]}
            )
        ).status_code == 409
    assert e.get(task["task_id"]) == task


@run
async def test_legacy_observations_require_reads_and_never_infer_hashes(e):
    from .test_experience import persist

    t = await handoff(e)
    rename(e, "demo", "next")
    for a in t["attempts"]:
        del a["assignment_event"]
    persist(e, t)
    e.db.execute("""UPDATE events SET sanitized_payload=CASE WHEN event_type='PROVIDER_ASSIGNED'
                THEN json_remove(sanitized_payload,'$.replay.assignment')
                ELSE json_remove(sanitized_payload,'$.replay') END
                WHERE event_type IN ('PROVIDER_ASSIGNED','FALLBACK_ACTIVATED','TOOL_COMPLETED')""")
    rows = observations(await timeline(e, "next"))
    assert len(rows) == 6 and rows[1]["digest"] == t["profile"]["selected"]["verify"]
    del t["attempts"][0]["skills_v1"]
    t["attempts"][1]["inspection"]["skills_read"] = []
    persist(e, t)
    e.db.execute(
        """UPDATE events SET sanitized_payload=json_set(sanitized_payload,'$.replay.digest',?)
                WHERE event_id=?""",
        ("f" * 64, rows[1]["id"]),
    )
    skills = [r for r in observations(await timeline(e, "next")) if "skill" in r]
    assert (
        len(skills) == 1
        and skills[0]["skill"] == "verify"
        and "digest" not in skills[0]
    )
    del t["attempts"][0]["inspection"]
    persist(e, t)
    assert not any("skill" in r for r in observations(await timeline(e, "next")))


@run
async def test_damaged_and_late_receipts_do_not_create_versions(e):
    from .test_experience import persist

    t = await handoff(e)
    rename(e, "demo", "next")
    rows = observations(await timeline(e, "next"))
    first, read, transfer, second, geometry, verify = [r["id"] for r in rows]
    e.db.execute(
        """UPDATE events SET timestamp=? WHERE event_id=?""",
        (t["attempts"][1]["at"], read),
    )
    e.db.execute(
        """UPDATE events SET sanitized_payload=json_set(sanitized_payload,'$.replay.skill_digest',?)
                WHERE event_id=?""",
        ("0" * 64, geometry),
    )
    e.db.execute(
        """UPDATE events SET sanitized_payload=json_set(sanitized_payload,'$.from','strata')
                WHERE event_id=?""",
        (transfer,),
    )
    assert [r["id"] for r in observations(await timeline(e, "next"))] == [
        first,
        second,
        verify,
    ]
    t["attempts"][1]["assigned_model"] = "replaced"
    persist(e, t)
    assert [r["id"] for r in observations(await timeline(e, "next"))] == [first]
    for field in ("history_binding", "history_policy", "repository_id", "root"):
        persist(e, t | {field: "wrong"})
        assert not observations(await timeline(e, "next"))
    persist(e, t)
    e.db.execute(
        "UPDATE events SET sanitized_payload='{}' WHERE event_type='PROJECT_RENAMED'"
    )
    assert not observations(await timeline(e, "next"))


@run
async def test_registration_changes_during_read_and_between_pages(e):
    import pytest

    from worker import monitor_history

    await handoff(e)
    rename(e, "demo", "next")
    prev = await timeline(e, "next")
    real = monitor_history.offload

    async def rotating(fn, *args):
        value = await real(fn, *args)
        if fn == experience._read_page:
            rename(e, "next", "away")
            rename(e, "away", "next")
        return value

    with (
        patch.object(monitor_history, "offload", rotating),
        pytest.raises(ValueError, match="registration changed"),
    ):
        await timeline(e, "next")
    with pytest.raises(ValueError, match="history scope changed"):
        await timeline(e, "next", prev["page_cursor"])
    assert len(observations(await timeline(e, "next"))) == 6
    assert not e.experience_readers and not e.db.in_transaction


@host
@run
async def test_no_live_output_or_restore_alias(e):
    import pytest

    from worker import lab_restore

    from .test_decision_compare import FIRST
    from .test_decision_evidence import integrate
    from .test_decision_history import save

    save(e, FIRST)
    task = await integrate(e)
    page = await timeline(e, "demo")
    link = next(r["output"] for r in page["timeline"] if r["event"] == "TEST_COMPLETED")
    integrated = next(
        r for r in page["timeline"] if r["event"] == "INTEGRATION_COMPLETED"
    )
    assert integrated["restorable"]
    rename(e, "demo", "next")
    items = [
        r
        for r in (await timeline(e, "next"))["timeline"]
        if r.get("task_id") == task["task_id"]
    ]
    assert items and all("output" not in r and "restorable" not in r for r in items)
    with pytest.raises(ValueError):
        lab_replay.read_output(e, "next", link["event"], link["ref"], 0)
    state = experience.request(e, "next", None, 1, replay={})
    with pytest.raises(ValueError, match="unbound event"):
        lab_restore.resolve(
            e,
            "next",
            state,
            lab_restore.Source(
                event_id=integrated["id"], revision=integrated["revision"]
            ),
        )


@run
async def test_lookup_uses_only_visible_keys(e):
    from worker import assignment_history, history_registration

    task = await handoff(e)
    with e.transaction():
        e.db.executemany(
            "INSERT INTO jobs(id, project, body) VALUES(?, 'demo', '{}')",
            ((f"{n:032x}",) for n in range(20000)),
        )
        e.db.executemany(
            """INSERT INTO events(project_id,source,event_type,sanitized_payload)
            VALUES('demo','worker','UNRELATED','{}')""",
            [()] * 20000,
        )
    rename(e, "demo", "next")
    state = experience.request(e, "next", None, 1, replay={})
    observed = experience.read_git(state, "next")
    rows = e.db.execute(
        """SELECT * FROM events WHERE task_id=? AND event_type='PROVIDER_ASSIGNED'
           ORDER BY event_id DESC LIMIT 1""",
        (task["task_id"],),
    ).fetchall()
    e.db.set_progress_handler(lambda: 1, 2000)
    try:
        high = history_registration.latest(e, "next")
        result = assignment_history.renamed(e, "next", rows, {}, state, observed, high)
    finally:
        e.db.set_progress_handler(None, 0)
    assert list(result) == [rows[0]["event_id"]]
    assert result[rows[0]["event_id"]]["assigned_model"] == "test-second"


@run
async def test_retained_metadata_survives_cleanup_without_content(e):
    task = await handoff(e)
    key = task["task_id"]
    expiry = task["updated"] + 86400 * (1 + e.cfg.workspace_retention)
    with patch("worker.engine.time.time", return_value=expiry):
        e.cleanup(key)
    sanitized = e.get(key)
    assert sanitized["cleaned"] and not sanitized["task"] and not sanitized["summary"]
    rows = observations(await timeline(e, "demo"))
    assert len(rows) == 6
    rename(e, "demo", "next")
    page = await timeline(e, "next")
    assert [r["id"] for r in observations(page)] == [r["id"] for r in rows]
    assert all(
        not r.get("output") and not r.get("restorable")
        for r in page["timeline"]
        if r.get("task_id") == key
    )
    assert e.get(key) == sanitized
