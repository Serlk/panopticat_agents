"""Full-JSON control, including valid, revoked and tampered event links."""

import json
import sqlite3

import pytest

from worker import experience as ex
from worker import lab_replay, monitor_history

from .experience_history_pilot import compare, populate
from .test_system import e as e  # noqa: PLC0414
from .test_system import pages, run
from .test_task_outputs import check, edit


@pytest.mark.parametrize("historical", [True, False])
def test_decisions_and_events_match_full_ledger(e, historical):
    populate(e, 161, "linked")
    state = ex.request(e, "demo", None, 40)
    state.update(replay={} if historical else None, historical=historical)
    observed = ex.read_git(state, "demo")
    result = compare(e, state, observed, 1)
    assert result["entries"] == result["events"] == 40
    sizes = result["selected_body_bytes"]
    assert sizes["projected"] < sizes["full"] // 10
    key = f"{161:032x}"
    changed = e.get(key)
    changed["tests"][-1]["exit"] = 1
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(changed), key))
    assert all(
        x.get("task_id") != key or x["status"] not in {"APPROVED", "INTEGRATED"}
        for x in ex.projection(e, "demo", state, observed)["entries"]
    )
    compare(e, state, observed, 1)


@run
async def test_mixed_events_keep_exact_receipts_only_for_operator(e):
    e.register(e.cwd, "demo")
    key = await edit(e, "command")
    for n in range(18):
        await check(e, key, f"run {n}")
    pages(e, key)
    t = e.task(key)
    e.approve(key, t["result_revision"], "Independent fixture review of the last test")
    t = e.task(key)
    assert len(json.dumps(t["outputs_v1"])) > 8192
    e.emit("TASK_COMPLETED", t)
    state = ex.request(e, "demo", None, 40)
    state.update(replay={}, historical=False)
    observed = ex.read_git(state, "demo")
    compare(e, state, observed, 1)
    result = ex.projection(e, "demo", state, observed)
    outputs = [x["output"] for x in result["timeline"] if "output" in x]
    assert len(outputs) == 20 and outputs[0] == outputs[1]
    assert all(x["status"] == "LINKED" for x in outputs)
    link = outputs[0]
    assert (
        lab_replay.read_output(e, "demo", link["event"], link["ref"], 0)["output"]
        == "run 17"
    )
    agent = state | {"replay": None}
    assert all(
        "output" not in x for x in ex.projection(e, "demo", agent, observed)["timeline"]
    )
    t["outputs_v1"]["items"]["t18"]["exit"] = 1
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(t), key))
    compare(e, state, observed, 1)
    outputs = [
        x["output"]
        for x in ex.projection(e, "demo", state, observed)["timeline"]
        if "output" in x
    ]
    assert [x["status"] for x in outputs[:3]] == ["INVALID", "INVALID", "LINKED"]
    with pytest.raises(ValueError):
        lab_replay.read_output(e, "demo", link["event"], link["ref"], 0)


@pytest.mark.parametrize("suffix", [",}", "}\0extra"])
def test_permissive_sqlite_json_cannot_resurrect_a_corrupt_approval(e, suffix):
    populate(e, 1, "linked")
    state = ex.request(e, "demo", None, 40)
    state["historical"] = False
    observed = ex.read_git(state, "demo")
    assert ex.projection(e, "demo", state, observed)["entries"]
    key, raw = e.db.execute("SELECT id,body FROM jobs").fetchone()
    assert len(raw) > 8192 and raw.endswith("}")
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (raw[:-1] + suffix, key))
    with pytest.raises(json.JSONDecodeError):
        e.recovery_jobs()
    assert e.db.execute(monitor_history.BLOCK_QUERY).fetchone()[2] == raw[:-1] + suffix
    with pytest.raises((json.JSONDecodeError, sqlite3.OperationalError)):
        ex.projection(e, "demo", state, observed)
