"""Read-only decision history under a new ID, on disposable Git repositories."""

import json
from unittest.mock import patch

from worker import center, decision_compare, experience, integration, task_outputs

from .test_decision_compare import FIRST
from .test_decision_evidence import integrate
from .test_decision_history import save
from .test_monitor_history import paired
from .test_profiles import add, put
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def rename(e, old, new):
    e.cfg.allowed_projects[new] = e.cfg.allowed_projects.pop(old)
    assert e.register(e.cwd, new) == new


async def latest(e, pid):
    page = await experience.async_snapshot(e, pid, replay={})
    return page["decisions"][0]["decision_cursor"]


async def compare(client, pid, cursor):
    return await client.get(
        f"/api/lab/{pid}/decision-comparison",
        headers={"X-Decision-Reference": cursor},
    )


async def output(client, pid, link, offset=0):
    return await client.get(
        f"/api/lab/{pid}/output/{link['event']}?offset={offset}",
        headers={"X-Output-Reference": link["ref"]},
    )


@host
@run
async def test_two_renames_and_reused_id_preserve_one_independent_check(e):
    import pytest

    save(e, FIRST)
    task = await integrate(e)
    key = task["task_id"]
    cursor = await latest(e, "demo")
    old = (await decision_compare.read(e, "demo", cursor))["after"]["evidence"]
    rename(e, "demo", "next")
    rename(e, "next", "current")
    add(e, "demo")
    put(e, "demo", text="priority=1")
    assert e.get(key) == task
    with pytest.raises(ValueError):
        integration.review_events(e, task, len(task["history"]) - 3)
    with pytest.raises(ValueError):
        task_outputs.read(e, key)
    new = await latest(e, "current")
    app = center.app_for(e)
    async with paired(e, app, "control") as c:
        assert (await compare(c, "current", cursor)).status_code == 409
        response = await compare(c, "current", new)
        assert response.status_code == 200
        proof = response.json()["after"]["evidence"]
        assert proof | {"output": old["output"]} == old
        link = proof["output"]
        assert (
            link["event"] == old["output"]["event"]
            and link["ref"] != old["output"]["ref"]
        )
        assert all(
            w not in response.text
            for w in ("original prose", str(e.cwd), "synthetic edit")
        )
        result = await output(c, "current", link)
        assert result.status_code == 200 and result.json()["status"] == "VERIFIED"
        assert result.json()["ref"] == link["ref"]
        assert (await output(c, "current", link, 1)).json()["output"] == result.json()[
            "output"
        ][1:]
        for pid, other in (
            ("current", old["output"]),
            ("demo", old["output"]),
            ("demo", link),
            ("current", link | {"event": link["event"] + 1}),
            ("current", link | {"ref": link["ref"] + "a"}),
        ):
            assert (await output(c, pid, other)).status_code == 409
    async with paired(e, app, "read") as viewer:
        assert (await output(viewer, "current", link)).status_code == 403
    assert e.get(key) == task
    with pytest.raises(ValueError):
        integration.review_events(e, task, len(task["history"]) - 3)


@host
@run
async def test_chain_must_belong_to_one_registration_and_one_revision(e):
    save(e, FIRST)
    approve = e.approve
    between = []

    def record(*args):
        between.append(e.emit("FIXTURE_BOUNDARY", project="demo"))
        return approve(*args)

    with patch.object(e, "approve", side_effect=record):
        task = await integrate(e)
    rename(e, "demo", "next")
    rename(e, "next", "current")
    pid = "current"
    key = task["task_id"]
    cursor = await latest(e, pid)
    initial = (await decision_compare.read(e, pid, cursor))["after"]["evidence"][
        "output"
    ]
    entry = e.db.execute(
        "SELECT * FROM events WHERE event_type='PROJECT_RENAMED' ORDER BY event_id LIMIT 1"
    ).fetchone()
    async with paired(e, center.app_for(e), "control") as c:

        async def reject():
            assert (await output(c, pid, initial)).status_code == 409
            data = await decision_compare.read(e, pid, cursor)
            assert "evidence" not in data["after"]

        for field, bad in (
            ("schema_version", 2),
            ("source", "codex"),
            ("task_id", key),
            ("event_type", "PROJECT_REGISTERED"),
            ("sanitized_payload", "{}"),
            ("sanitized_payload", '{"replay":{"previous":"foreign"}}'),
        ):
            e.db.execute(
                f"UPDATE events SET {field}=? WHERE event_id=?",
                (bad, entry["event_id"]),
            )
            await reject()
            e.db.execute(
                f"UPDATE events SET {field}=? WHERE event_id=?",
                (entry[field], entry["event_id"]),
            )
        for field, bad in (
            ("root", str(e.root)),
            ("project", "next"),
            ("history_policy", "wrong"),
            ("output_binding", "wrong"),
            ("repository_id", "e" * 24),
            ("pending_rollback", True),
            ("cleaned", True),
        ):
            e.db.execute(
                "UPDATE jobs SET body=? WHERE id=?",
                (json.dumps(task | {field: bad}), key),
            )
            await reject()
            e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(task), key))
        e.db.execute("UPDATE jobs SET project='next' WHERE id=?", (key,))
        await reject()
        e.db.execute("UPDATE jobs SET project='demo' WHERE id=?", (key,))
        assert (await output(c, pid, initial)).status_code == 200
        # A re-registration between the independent test and the applied
        # change breaks the chain, regardless of timestamp ordering.
        assert len(between) == 1 and between[0] > initial["event"]
        e.db.execute(
            "UPDATE events SET event_type='PROJECT_REGISTERED' WHERE event_id=?",
            (between[0],),
        )
        await reject()
    assert not e.experience_readers and not e.db.in_transaction


@host
@run
async def test_old_id_is_not_a_grant_and_revocation_during_read_wins(e):
    save(e, FIRST)
    task = await integrate(e)
    rename(e, "demo", "next")
    cursor = await latest(e, "next")
    link = (await decision_compare.read(e, "next", cursor))["after"]["evidence"][
        "output"
    ]
    real_read = task_outputs._read

    def invalidate(*args):
        data = real_read(*args)
        assert not e.db.in_transaction
        e.db.execute(
            "UPDATE jobs SET body=json_set(body,'$.rollback','recorded') WHERE id=?",
            (task["task_id"],),
        )
        return data

    async with paired(e, center.app_for(e), "control") as c:
        with patch.object(task_outputs, "_read", side_effect=invalidate) as read:
            reply = await output(c, "next", link)
            assert reply.status_code == 409 and "output" not in reply.json()
            assert read.call_count == 1
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?", (json.dumps(task), task["task_id"])
        )
        with patch.object(task_outputs, "_read", side_effect=FileNotFoundError):
            assert (await output(c, "next", link)).json()["status"] == "MISSING"
        with patch.object(task_outputs, "_read", return_value=(b"replacement", 1)):
            assert (await output(c, "next", link)).json()["status"] == "INVALID"
        with patch.object(task_outputs, "_read", side_effect=AssertionError):
            put(e, "next", version=2, text="priority=3")
            assert (await output(c, "next", link)).status_code == 409
    assert not e.experience_readers and not e.db.in_transaction


@host
@run
async def test_each_published_side_retains_its_own_name_and_check(e):
    save(e, FIRST)
    left = await integrate(e)
    rename(e, "demo", "next")
    right = await integrate(
        e, pid="next", version=2, body="## Context\nSecond change\n"
    )
    rename(e, "next", "current")
    pid = "current"
    cursor = await latest(e, pid)
    data = await decision_compare.read(e, pid, cursor)
    async with paired(e, center.app_for(e), "control") as c:
        for side, task in (("before", left), ("after", right)):
            proof = data[side]["evidence"]
            ref = proof["output"]
            assert proof["task_id"] == task["task_id"]
            assert ref["event"] == task["outputs_v1"]["items"]["t1"]["event_id"]
            response = await output(c, pid, ref)
            assert (
                response.status_code == 200 and response.json()["status"] == "VERIFIED"
            )
            assert response.json()["artifact"]["revision"] == task["result_revision"]
        swap = data["after"]["evidence"]["output"] | {
            "ref": data["before"]["evidence"]["output"]["ref"]
        }
        assert (await output(c, pid, swap)).status_code == 409
        rename(e, pid, "another")
        assert (await output(c, "another", ref)).status_code == 409
        rename(e, "another", pid)
        assert (await output(c, pid, ref)).status_code == 409
        fresh = await decision_compare.read(e, pid, await latest(e, pid))
        rebound = fresh["after"]["evidence"]["output"]
        assert rebound["event"] == ref["event"]
        assert (await output(c, pid, rebound)).status_code == 200


def test_registration_lookup_stays_sparse(e):
    from worker import decision_evidence

    e.register(e.cwd, "demo")
    first = e.emit("FIXTURE_TEST", project="demo")
    with e.transaction():
        e.db.executemany(
            """INSERT INTO events(project_id,source,event_type,sanitized_payload)
          VALUES('demo','worker','UNRELATED','{}')""",
            [()] * 20000,
        )
    rename(e, "demo", "next")
    end = e.db.execute(
        "SELECT event_id FROM events WHERE event_type='PROJECT_RENAMED'"
    ).fetchone()[0]
    e.db.set_progress_handler(lambda: 1, 1000)
    try:
        assert decision_evidence.boundary(e, "next", first) == ("demo", end)
        assert decision_evidence.boundary(e, "next", end) == ("next", None)
        assert decision_evidence.registration(e, "next", end, end) == [end, end]
    finally:
        e.db.set_progress_handler(None, 0)
