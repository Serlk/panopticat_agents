"""Incremental, session-bound dashboard reads on a disposable ledger."""

import json
from unittest.mock import patch

from worker import center, semantic_preflight

from .test_monitor_history import entry, paired, put
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


async def read(client, version="init"):
    result = await client.get("/api/monitor", headers={"X-Worker-Snapshot": version})
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    assert b"private-test-data" not in result.content
    return result.json()


def card(e, key, job_id=None, **extra):
    body = {
        "task_id": key,
        "source": "plan",
        "created": 10,
        "updated": 20,
        "title": "fixture",
        "history": [],
        **extra,
    }
    e.db.execute(
        "INSERT OR REPLACE INTO cards VALUES (?,?,?,1,?)",
        (key, "demo", json.dumps(body), job_id),
    )


@run
async def test_worker_revision_per_session_and_fresh_cards(e):
    put(e, entry(e, 1), entry(e, 2))
    card(e, "chat", source="codex", status="RUNNING")
    app = center.app_for(e)
    async with (
        paired(e, app, "read") as c,
        paired(e, app, "read") as other,
        paired(e, app, "control") as owner,
    ):
        legacy = (await c.get("/api/monitor")).json()
        first = await read(c)
        assert "worker_snapshot" not in legacy and first["tasks"] == legacy["tasks"]
        version = first["worker_snapshot"]
        assert first["worker_count"] == 2
        e.emit("LAB_EXAMPLE", project="demo")
        e.emit("NEW_EVENT", project="demo")
        card(e, "chat", source="codex", status="RUNNING", title="updated")
        with patch.object(
            semantic_preflight, "project_views", side_effect=AssertionError
        ):
            follow = await read(c, version)
        assert follow["worker_snapshot"] == version and "tasks" not in follow
        assert (
            follow["cards"][0]["title"] == "updated"
            and follow["cards"][0]["status"] == "STALE"
        )
        assert follow["events"][0]["event_type"] == "NEW_EVENT"
        assert not any(row["event_type"].startswith("LAB_") for row in follow["events"])
        expected = (await c.get("/api/monitor")).json()
        assert first["tasks"][:2] + follow["cards"] == expected["tasks"]
        for client in (other, owner):
            reset = await read(client, version)
            assert (
                reset["tasks"] == expected["tasks"]
                and reset["worker_snapshot"] != version
            )
        assert "tasks" in await read(c, "0" * 64)
        assert (await c.get("/api/monitor")).json()["tasks"] == expected["tasks"]


@run
async def test_same_id_and_time_replacement_cleanup_and_policy_changes(e):
    row = entry(e, 1)
    put(e, row)
    async with paired(e, center.app_for(e), "read") as c:
        first = await read(c)
        version = first["worker_snapshot"]
        # No event, new row or timestamp. The body alone must invalidate.
        e.db.execute(
            "UPDATE jobs SET body=?", (json.dumps(row | {"task": "replacement"}),)
        )
        update = await read(c, version)
        assert update["tasks"][0]["title"] == "replacement"
        assert update["worker_snapshot"] != version
        e.cfg.allowed_projects["demo"].test = []
        update = await read(c, update["worker_snapshot"])
        assert update["tasks"][0]["test_configured"] is False
        with patch.object(
            semantic_preflight,
            "permissions",
            return_value={"demo": ((1, "r", "id", "policy"), ["codex"])},
        ):
            granted = await read(c, update["worker_snapshot"])
            assert granted["tasks"] == update["tasks"]
            assert "cards" in await read(c, granted["worker_snapshot"])
        revoked = await read(c, granted["worker_snapshot"])
        assert revoked["tasks"] == update["tasks"]
        e.db.execute("UPDATE jobs SET body=?", (json.dumps(row | {"cleaned": True}),))
        empty = await read(c, revoked["worker_snapshot"])
        assert empty["tasks"] == [] and empty["worker_count"] == 0


@run
async def test_link_edits_update_worker_parents_and_preserve_receipts(e):
    prior = entry(e, 1, cleaned=True, retry_id=f"{2:032x}")
    current = entry(e, 2)
    parent = entry(e, 3)
    receipt = entry(e, 4, cleaned=True)
    put(e, prior, current, parent, receipt)
    card(e, "parent", parent["task_id"])
    card(e, "child", prior["task_id"])
    card(e, "cleaned", receipt["task_id"])
    async with paired(e, center.app_for(e), "control") as c:
        initial = await read(c)
        card(e, "child", prior["task_id"], parent_id="parent")
        changed = await read(c, initial["worker_snapshot"])
        assert changed["tasks"] == (await c.get("/api/monitor")).json()["tasks"]
        assert changed["tasks"][1]["parent_id"] == parent["task_id"]
        assert changed["tasks"][1]["planning_parent"] == "parent"
        follow = await read(c, changed["worker_snapshot"])
        assert (
            follow["cards"] == changed["tasks"][2:]
            and follow["cards"][0]["source"] == "receipt"
        )


@run
async def test_conditional_hit_does_not_skip_post_read_grant_validation(e):
    put(e, entry(e, 1))
    app = center.app_for(e)
    grants = {"demo": ((1, "r", "id", "policy"), ["codex"])}
    async with paired(e, app, "read") as client:
        with patch.object(semantic_preflight, "permissions", return_value=grants):
            first = await read(client)
        with (
            patch.object(semantic_preflight, "permissions", side_effect=[grants, {}]),
            patch.object(
                semantic_preflight, "project_views", side_effect=AssertionError
            ),
        ):
            response = await client.get(
                "/api/monitor",
                headers={"X-Worker-Snapshot": first["worker_snapshot"]},
            )
        assert response.status_code == 409
        assert (
            b"cards" not in response.content
            and b"worker_snapshot" not in response.content
        )
