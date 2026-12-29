"""Event-specific log access with isolated fake adapters and temporary state."""

import json
import time
from unittest.mock import patch

import pytest

from worker import center, experience, runtime, task_outputs, trees
from worker.engine import Engine

from .monitor_workers_pilot import Panel
from .test_monitor_history import paired
from .test_providers import Fake, configure
from .test_system import e as e  # noqa: PLC0414
from .test_system import pages, run, submit
from .test_task_outputs import check, edit


async def history(e):
    result = await experience.async_snapshot(e, "demo", replay={})
    return [row for row in result["timeline"] if "output" in row]


async def get(c, link, *, offset=0, pid="demo"):
    return await c.get(
        f"/api/lab/{pid}/output/{link['event']}?offset={offset}",
        headers={"X-Output-Reference": link["ref"]},
    )


@run
async def test_history_pages_are_bound_and_private(e):
    e.register(e.cwd, "demo")
    i = await edit(e, "😀" + "a" * 7999 + "tail")
    await check(e, i, "old", 1)
    await check(e, i, "new")
    pages(e, i)
    t = e.task(i)
    e.approve(i, t["result_revision"], "Independent fixture check")
    with patch.object(task_outputs, "_read", side_effect=AssertionError):
        approval, second, first, cmd = await history(e)
    assert cmd["event"] == "TOOL_COMPLETED" and cmd["provider"] == "kimi"
    assert cmd["attempt"] == 1 and cmd["digest"] == t["result_revision"]
    assert (
        approval["event"] == "REVIEW_APPROVED"
        and approval["output"] == second["output"]
    )
    assert second["passed"] and not first["passed"]
    assert first["output"]["number"] == 1 and first["output"]["status"] == "LINKED"
    assert second["output"]["number"] == 2
    assert "output" not in json.dumps(experience.snapshot(e, "demo")["timeline"])
    link = cmd["output"]
    assert link["ref"] not in json.dumps(e.events())
    assert all("replay" not in row["sanitized_payload"] for row in e.events())
    app = center.app_for(e)
    async with paired(e, app, "read") as viewer:
        assert (await get(viewer, link)).status_code == 403
    async with paired(e, app, "control") as c:
        one = (await get(c, link)).json()
        assert one["ref"] == link["ref"] and one["next_offset"] == 8000
        assert (await get(c, link, offset=8000)).json()["output"] == "tail"
        assert (await get(c, first["output"])).json()["output"] == "old"
        assert (await get(c, approval["output"])).json()["output"] == "new"
        assert (await get(c, link, pid="other")).status_code == 409
        assert (await get(c, link | {"ref": first["output"]["ref"]})).status_code == 409
        assert (await c.get(f"/api/lab/demo/output/{link['event']}")).status_code == 409
        assert link["ref"] not in (await c.get("/api/monitor")).text
        e.cfg.allowed_projects["demo"].exclude.append("more/")
        assert (await get(c, link)).status_code == 409
        assert not await history(e)


@run
async def test_coincident_checks_and_event_replay(e):
    e.register(e.cwd, "demo")
    i = await edit(e)
    now = time.time()
    with patch("time.time", return_value=now):
        await check(e, i, "same")
        await check(e, i, "same")
    second, first, _ = await history(e)
    assert first["at"] == second["at"] and first["digest"] == second["digest"]
    assert first["output"]["ref"] != second["output"]["ref"]
    assert first["output"]["event"] == first["id"]
    cloned = e.db.execute(
        "SELECT sanitized_payload FROM events WHERE event_id=?", (first["id"],)
    ).fetchone()[0]
    new_id = e.emit("TEST_COMPLETED", e.task(i), at=now, payload=json.loads(cloned))
    other = Engine(e.cfg, e.cwd, existing=True)
    try:
        rows = await history(other)
        assert rows[0]["id"] == new_id and rows[0]["output"] == {"status": "INVALID"}
        assert rows[1]["output"] == second["output"]
        async with paired(other, center.app_for(other), "control") as c:
            assert (
                await get(c, first["output"] | {"event": new_id})
            ).status_code == 409
            assert (await get(c, second["output"])).json()["output"] == "same"
    finally:
        other.db.close()


async def switched_owner(e):
    e.register(e.cwd, "demo")

    async def earlier(*args):
        await args[-1]("one")
        raise runtime.Failure("quota")

    async def later(*args):
        await args[-1]("two")
        return "s", {"summary": "result"}, 1

    configure(e, Fake("kimi", earlier), Fake("codex", later))

    async def offline(cfg, files, **kw):
        n = "second" if "added.py" in files else "first"
        return (
            files | {"added.py": trees.encode(n.encode())},
            {},
            {"code": 0, "output": n},
        )

    with patch.object(runtime, "offline", offline):
        t = await submit(e, provider="kimi")
    assert t["owner"] == "codex" and len(t["attempts"]) == 2
    return t


@run
async def test_ownership_switch_does_not_relabel_previous_commands(e):
    t = await switched_owner(e)
    later, earlier = await history(e)
    assert (later["provider"], later["attempt"]) == ("codex", 2)
    assert (earlier["provider"], earlier["attempt"]) == ("kimi", 1)
    assert earlier["digest"] != later["digest"] == t["result_revision"]
    async with paired(e, center.app_for(e), "control") as c:
        assert (await get(c, earlier["output"])).json()["output"] == "first"
        assert (await get(c, later["output"])).json()["output"] == "second"
        e.reject(t["task_id"], "test cleanup")
        with patch(
            "time.time",
            return_value=time.time() + 86400 * (e.cfg.workspace_retention + 1),
        ):
            e.cleanup(t["task_id"])
        assert (await get(c, earlier["output"])).status_code == 409
        assert [x["output"] for x in await history(e)] == [{"status": "CLEANED"}] * 2


@run
async def test_event_rollback_and_unrecorded_logs(e):
    e.register(e.cwd, "demo")
    i = await edit(e)
    t = e.task(i)
    e.emit("TEST_COMPLETED", t, payload={"exit": 0})
    e.emit(
        "TOOL_COMPLETED",
        t,
        payload={
            "tool": "workspace.execute",
            "exit": 0,
            "replay": {"output_limit": True},
        },
    )
    rows = await history(e)
    assert [r["output"]["status"] for r in rows] == ["LIMIT", "UNRECORDED", "LINKED"]
    e.db.execute("""CREATE TEMP TRIGGER fail_insert BEFORE INSERT ON events
        WHEN NEW.event_type='TEST_COMPLETED' BEGIN SELECT RAISE(IGNORE); END""")
    with pytest.raises(ValueError, match="output event missing"):
        await check(e, i, "uncommitted")
    assert not e.task(i)["tests"] and not e.task(i).get("tested")
    assert [r["id"] for r in rows] == [r["id"] for r in await history(e)]


@run
async def test_monitor_ignores_only_private_receipts(e):
    e.register(e.cwd, "demo")
    i = await edit(e)
    t = e.task(i)
    for n in range(1, 128):
        task_outputs.publish(
            t,
            {"sha256": "a" * 64, "bytes": 4096},
            check=False,
            before=t["result_revision"],
            code=0,
            at=14.0,
            event_id=1000 + n,
        )
        t["artifact_count"] += 1
    t["summary"] = '\u2603 "outputs_v1" is a literal'
    e.save(t)
    async with paired(e, center.app_for(e), "control") as c:
        panel = Panel(c, True)
        panel.decode(await panel.fetch())
        assert panel.workers == (await c.get("/api/monitor")).json()["tasks"]
        assert panel.workers[0]["summary"] == t["summary"]
        t["summary"] = "later"
        e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(t), i))
        panel.decode(await panel.fetch())
        assert panel.workers[0]["summary"] == "later"
        assert panel.workers == (await c.get("/api/monitor")).json()["tasks"]


@run
async def test_approval_of_pre_link_check_does_not_invent_invalid_event(e):
    e.register(e.cwd, "demo")
    i = await edit(e)
    await check(e, i, "old format")
    t = e.task(i)
    t["outputs_v1"]["items"].pop("t1")
    test = t["tests"].pop()
    task_outputs.publish(
        t,
        task_outputs.stage(e, i, "old format"),
        check=True,
        before=test["revision"],
        code=0,
        at=test["at"],
    )
    t["tests"].append(test)
    e.save(t)
    e.db.execute(
        "UPDATE events SET sanitized_payload=json_remove(sanitized_payload,'$.replay.check') WHERE event_type='TEST_COMPLETED'"
    )
    pages(e, i)
    e.approve(i, t["result_revision"], "Independent control of a legacy output")
    approval, old, _ = await history(e)
    assert approval["reviewer"] == "codex"
    assert approval["output"] == old["output"] == {"status": "UNRECORDED"}
    assert task_outputs.read(e, i)["output"] == "old format"


@run
async def test_readonly_successor_can_review_other_authors_work(e):
    e.register(e.cwd, "demo")

    async def earlier(*args):
        await args[-1]("edit")
        raise runtime.Failure("quota")

    async def later(*args):
        await args[-1]("read")
        return "s", {"summary": "no edits"}, 1

    configure(e, Fake("kimi", earlier), Fake("codex", later))

    async def offline(cfg, files, **kw):
        return (
            files | {"added.py": trees.encode(b"one")},
            {},
            {"code": 0, "output": "same"},
        )

    with patch.object(runtime, "offline", offline):
        t = await submit(e, provider="kimi")
    assert t["owner"] == "codex" and t["authors"] == ["kimi"]
    i = t["task_id"]
    await check(e, i, "verified")
    pages(e, i)
    e.approve(i, t["result_revision"], "Independent review, read-only successor")
    approval, test, _, _ = await history(e)
    assert approval["reviewer"] == "codex"
    assert approval["output"] == test["output"] and test["output"]["status"] == "LINKED"


@run
async def test_event_reference_cannot_follow_reused_database_id(e):
    e.register(e.cwd, "demo")
    i = await edit(e)
    await check(e, i, "first")
    old = (await history(e))[0]["output"]
    t = e.task(i)
    meta = t["outputs_v1"]["items"].pop("t1")
    entry = t["tests"].pop()
    task_outputs.publish(
        t,
        task_outputs.stage(e, i, "second"),
        check=True,
        before=meta["before"],
        code=0,
        at=meta["at"],
        event_id=meta["event_id"],
    )
    t["tests"].append(entry)
    e.save(t)
    fresh = (await history(e))[0]["output"]
    assert fresh["event"] == old["event"] and fresh["ref"] != old["ref"]
    async with paired(e, center.app_for(e), "control") as c:
        assert (await get(c, old)).status_code == 409
        assert (await get(c, fresh)).json()["output"] == "second"
