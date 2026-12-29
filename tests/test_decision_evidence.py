"""Proof of an integrated document change from disposable Git and real gate events."""

from unittest.mock import patch

from worker import center, decision_compare, runtime

from .test_decision_compare import FIRST, get, refs
from .test_decision_history import PATH, save
from .test_monitor_history import paired
from .test_profiles import put
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, job, run


async def integrate(e, pid="demo", *, change=True, version=1, body=None):
    async def edit(cfg, folder, prompt, sid, execute):
        command = "sed -i 's/a-b/a+b/' app.py"
        if body is not None:
            import base64

            encoded = base64.b64encode(body.encode()).decode()
            command += f" && printf %s {encoded} | base64 -d > docs/adr/003.md"
        elif change:
            command += " && sed -i 's/original prose/reviewed prose/' docs/adr/003.md"
        response = await execute(command)
        assert response["code"] == 0
        return "fixture", {"summary": "synthetic edit"}, 10

    with patch.object(runtime, "invoke", edit):
        key = e.submit(
            job(paths=["app.py", "docs/adr"]).model_copy(update={"project": pid})
        )["task_id"]
        await e.live[key]
    result = e.task(key)["result_revision"]
    await e.test(key)
    offset = 0
    while offset is not None:
        page = e.diff(key, offset, 16000)
        assert page["revision"] == result
        offset = page["next_offset"]
    e.approve(key, result, "Checked the disposable fixture diff")
    commit = e.apply(key, result)["commit"]
    put(
        e,
        pid,
        version=version,
        text=f'knowledge=["{PATH}"]\nverified_revision="{commit}"',
    )
    return e.get(key)


@host
@run
async def test_exact_application_and_link_to_check(e):
    save(e, FIRST)
    task = await integrate(e)
    a, b = await refs(e)
    async with paired(e, center.app_for(e), "control") as c:
        result = await get(c, b, a)
        assert result.status_code == 200
        data = result.json()
        assert "evidence" not in data["before"]
        link = data["after"]["evidence"]
        assert link["task_id"] == task["task_id"]
        assert link["reviewer"] == "codex"
        assert link["result_digest"] == task["result_revision"]
        assert link["test_at"] == task["tests"][-1]["at"]
        assert link["reviewed_at"] == task["decision"]["at"]
        assert link["integrated_at"] == task["history"][-1][0]
        for secret in (
            "reviewed prose",
            "synthetic edit",
            "Checked the disposable",
            "app.py",
            str(e.cwd),
        ):
            assert secret not in result.text
        check = link["output"]
        assert check["status"] == "LINKED" and check["kind"] == "check"
        response = await c.get(
            f"/api/lab/demo/output/{check['event']}",
            headers={"X-Output-Reference": check["ref"]},
        )
        assert response.status_code == 200 and response.json()["status"] == "VERIFIED"
        e.apply(task["task_id"], task["result_revision"], rollback=True)
        assert "evidence" not in (await get(c, b)).json()["after"]


@host
@run
async def test_same_path_in_scope_but_untouched(e):
    save(e, FIRST)
    await integrate(e, change=False)
    _, b = await refs(e)
    data = await decision_compare.read(e, "demo", b)
    assert data["identical"] and "evidence" not in data["after"]


@host
@run
async def test_proof_rejects_replaced_events_mutable_rows_and_late_results(e):
    import json
    from copy import deepcopy

    from worker import decision_evidence, experience, lab_replay

    save(e, FIRST)
    task = await integrate(e)
    _, cursor = await refs(e)
    token = lab_replay.resume(cursor, None)
    state = experience.request(e, "demo", token["before"], 1, token)
    key = task["task_id"]

    def proof():
        return decision_evidence.link(e, "demo", state, PATH, task["base_revision"])

    assert proof()
    for replacement in [
        {"project": "foreign"},
        {"repository_id": "0" * 24},
        {"history_binding": "x"},
        {"history_policy": "x"},
        {"shared_scope": True, "scope_policy": "x"},
        {"output_binding": "x"},
        {"base_revision": "1" * 40},
        {"paths": ["docs/other"]},
        {"paths": []},
        {"cleaned": True},
        {"rollback": "c" * 40},
        {"pending_rollback": "c" * 40},
        {"authors": ["codex"]},
        {"reviewed": None},
        {"tested": None},
        {"approval": None},
        {"owner": "codex"},
        {"commit": "a" * 40},
        {"pending_commit": "b" * 40},
        {"outputs_v1": None},
        {"approved_policy": {}},
        {"decision": task["decision"] | {"test_at": 1}},
        {"tests": [task["tests"][-1] | {"exit": 1}]},
    ]:
        e.db.execute(
            "UPDATE jobs SET body=? WHERE id=?", (json.dumps(task | replacement), key)
        )
        assert not proof(), replacement.keys()
    e.db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(task), key))
    assert proof()
    rows = e.db.execute(
        """SELECT * FROM events WHERE task_id=? AND event_type IN
        ('TEST_COMPLETED','REVIEW_APPROVED','INTEGRATION_STARTED','INTEGRATION_COMPLETED')
        ORDER BY event_id""",
        (key,),
    ).fetchall()
    assert len(rows) == 4
    for row in rows:
        raw = json.loads(row["sanitized_payload"])
        for attr in (
            "source",
            "schema_version",
            "correlation_id",
            "project_id",
            "timestamp",
        ):
            e.db.execute(
                f"UPDATE events SET {attr}=? WHERE event_id=?",
                ("other", row["event_id"]),
            )
            assert not proof(), attr
            e.db.execute(
                f"UPDATE events SET {attr}=? WHERE event_id=?",
                (row[attr], row["event_id"]),
            )
        for field in raw["replay"]:
            changed = deepcopy(raw)
            changed["replay"][field] = None
            e.db.execute(
                "UPDATE events SET sanitized_payload=? WHERE event_id=?",
                (json.dumps(changed), row["event_id"]),
            )
            assert not proof(), field
        e.db.execute(
            "UPDATE events SET sanitized_payload=? WHERE event_id=?",
            (row["sanitized_payload"], row["event_id"]),
        )
        assert proof()
    # Append a duplicate with a backdated timestamp after the profile. It
    # cannot mask the original or replace it if the original disappears.
    last = dict(rows[-1])
    del last["event_id"]
    original = last["dedupe"]
    last["dedupe"] = "duplicate"
    e.db.execute(
        f"INSERT INTO events ({','.join(last)}) VALUES ({','.join('?' * len(last))})",
        list(last.values()),
    )
    assert proof()
    e.db.execute("DELETE FROM events WHERE dedupe=?", (original,))
    e.db.execute("UPDATE events SET dedupe=? WHERE dedupe='duplicate'", (original,))
    assert not proof()
    assert "evidence" not in (await decision_compare.read(e, "demo", cursor))["after"]


@host
@run
async def test_integration_only_belongs_to_exact_commit_and_revocation_wins(e):
    from worker import decision_evidence, monitor_history, trees

    from .test_file_view import commit

    save(e, FIRST)
    task = await integrate(e)
    (e.cwd / "other.txt").write_text("another commit")
    commit(e.cwd)
    put(
        e,
        version=2,
        text=f'knowledge=["{PATH}"]\nverified_revision="{trees.head(e.cwd)}"',
    )
    first, second, third = await refs(e)
    data = await decision_compare.read(e, "demo", third)
    assert (
        data["identical"] and data["before"]["evidence"]["task_id"] == task["task_id"]
    )
    assert "evidence" not in data["after"]
    assert (
        "evidence"
        not in (await decision_compare.read(e, "demo", third, first))["after"]
    )
    offload = monitor_history.offload

    async def revoke(fn, *args):
        data = await offload(fn, *args)
        if fn == decision_evidence.changed_parents:
            assert not e.db.in_transaction
            e.db.execute(
                "UPDATE jobs SET body=json_set(body,'$.cleaned',1) WHERE id=?",
                (task["task_id"],),
            )
        return data

    with patch.object(monitor_history, "offload", revoke):
        data = await decision_compare.read(e, "demo", second, first)
        assert "evidence" not in data["after"]
    assert not e.db.in_transaction and e.experience_readers == 0


@host
def test_sparse_index_and_literal_path_changes(e):
    from worker import decision_evidence, file_view, trees

    from .test_file_view import commit

    e.register(e.cwd, "demo")
    _, git = file_view.project_git(e, "demo")
    path = "docs/adr/[1].md"
    target = e.cwd / path
    target.parent.mkdir(parents=True)
    target.write_text(FIRST)
    parent = trees.head(e.cwd)
    commit(e.cwd)
    added = trees.head(e.cwd)
    target.chmod(0o755)
    commit(e.cwd)
    chmod = trees.head(e.cwd)
    assert decision_evidence.changed_parents(git, path, {added, chmod}) == {
        added: parent
    }
    assert not decision_evidence.changed_parents(git, "docs/adr/1.md", {added})
    e.db.execute("""WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<20000)
        INSERT INTO events(timestamp,project_id,source,event_type,sanitized_payload)
        SELECT i,'demo','worker','INTEGRATION_COMPLETED',json_object('replay',json_object('revision',printf('%040x',i))) FROM n""")
    query = decision_evidence.LOOKUP
    args = ("demo", added, 30000)
    assert any(
        "replay_applied_commit" in r[-1]
        for r in e.db.execute("EXPLAIN QUERY PLAN " + query, args)
    )
    e.db.set_progress_handler(lambda: 1, 1000)
    try:
        assert not e.db.execute(query, args).fetchall()
    finally:
        e.db.set_progress_handler(None, 0)


@host
@run
async def test_two_integrations_never_share_check_receipts(e):
    save(e, FIRST)
    left = await integrate(e)
    right = await integrate(e, version=2, body="## Context\nSecond change\n")
    _, previous, current = await refs(e)
    data = await decision_compare.read(e, "demo", current)
    assert data == await decision_compare.read(e, "demo", previous, current)
    assert data == await decision_compare.read(e, "demo", current, previous)
    for side, task in (("before", left), ("after", right)):
        assert data[side]["revision"] == task["commit"]
        evidence = data[side]["evidence"]
        assert evidence["task_id"] == task["task_id"]
        assert (
            evidence["output"]["event"] == task["outputs_v1"]["items"]["t1"]["event_id"]
        )
    assert (
        data["before"]["evidence"]["output"]["ref"]
        != data["after"]["evidence"]["output"]["ref"]
    )
