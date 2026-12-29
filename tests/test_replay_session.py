"""Operator time travel under concurrent WAL retention and late publications."""

from unittest.mock import patch

import pytest

from worker import center, lab_replay, task_outputs
from worker import experience as ex

from .test_experience import persist, synthetic_analysis
from .test_lab_replay import lab, view
from .test_monitor_history import paired
from .test_output_history import get, history
from .test_replay_load import hold_reader
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run
from .test_task_outputs import check, edit


def ids(page):
    return [r["id"] for r in page["timeline"]]


@pytest.mark.parametrize("stream", ["events", "lab", "both"])
def test_late_burst_cannot_displace_frozen_pages(e, stream):
    e.register(e.cwd, "demo")
    task = synthetic_analysis(e, created=1)
    persist(e, task)
    for n in range(2, 10):
        e.emit("TASK_STARTED", task, at=n)
        lab(e, n, str(n))
    head = view(e, 10, limit=3)
    second = view(e, token=head["next_cursor"], limit=3)
    assert len(ids(second)) == 3
    with e.transaction():
        for n in range(128):
            if stream != "lab":
                e.emit("TASK_STARTED", task, at=7.5)
            if stream != "events":
                lab(e, 7.5, f"late-{n}")
    for cursor in (head["next_cursor"], second["page_cursor"]):
        fresh = view(e, token=cursor, limit=3)
        assert ids(fresh) == ids(second)
        assert lab_replay.resume(fresh["next_cursor"], None) == lab_replay.resume(
            second["next_cursor"], None
        )
    assert ids(view(e, 7.5, limit=3)) != ids(second)
    # Even the final page must not advertise more rows solely from later writes.
    last = head
    while last["more"]:
        last = view(e, token=last["next_cursor"], limit=3)
    e.emit("TASK_STARTED", task, at=1.5)
    lab(e, 1.5, "late-tail")
    repeat = view(e, token=last["page_cursor"], limit=3)
    assert ids(repeat) == ids(last) and not repeat["more"]


def test_tied_timestamp_cursor_seeks_instead_of_rescanning(e):
    e.register(e.cwd, "demo")
    task = synthetic_analysis(e, created=1)
    persist(e, task)
    first = e.emit("TASK_STARTED", task, at=5)
    first_lab = lab(e, 5, "old")
    with e.transaction():
        for n in range(10000):
            e.emit("TASK_STARTED", task, at=5)
            lab(e, 5, f"x-{n}")
    # Revisit a position at the bottom of each long tie group.
    cut = lab_replay.resume(view(e, 10)["page_cursor"], None)
    for rank, key in [(1, first), (0, -first_lab)]:
        token = lab_replay.cursor_for(cut | {"last": [5, rank, key + 1]})
        e.db.set_progress_handler(lambda: 1, 5000)
        try:
            assert ids(view(e, token=token)) == [key if rank else -key]
        finally:
            e.db.set_progress_handler(None, 0)


def expire(e, key):
    expiry = e.get(key)["updated"] + 86400 * (e.cfg.workspace_retention + 1)
    with patch("worker.engine.time.time", return_value=expiry):
        e.cleanup(key)


@run
async def test_real_cleanup_while_page_open_preserves_rows_and_revokes_links(e):
    e.register(e.cwd, "demo")
    key = await edit(e, "synthetic command")
    await check(e, key, "synthetic result")
    e.reject(key, "fixture")
    before = await ex.async_snapshot(e, "demo", replay={})
    old = [r["output"] for r in before["timeline"] if "output" in r]
    assert len(old) == 2 and all(r["status"] == "LINKED" for r in old)
    async with paired(e, center.app_for(e), "control") as c:
        async with hold_reader(
            e,
            c.get("/api/lab/demo/experience", params={"cursor": before["page_cursor"]}),
        ) as result:
            expire(e, key)
        assert result.result().status_code == 200
        page = result.result().json()
        assert ids(page) == ids(before)
        assert [r["output"] for r in page["timeline"] if "output" in r] == [
            {"status": "CLEANED"}
        ] * 2
        for link in old:
            assert (await get(c, link)).status_code == 409
            assert link["ref"] not in result.result().text


@run
async def test_cleanup_after_read_before_reauthorization(e):
    e.register(e.cwd, "demo")
    key = await edit(e, "private log")
    e.reject(key, "fixture")
    link = (await history(e))[0]["output"]
    original = task_outputs._read_page

    def clean(*args):
        data = original(*args)
        assert data["output"] == "private log"
        expire(e, key)
        return data

    async with paired(e, center.app_for(e), "control") as c:
        with patch.object(task_outputs, "_read_page", clean):
            reply = await get(c, link)
        assert reply.status_code == 409 and "private log" not in reply.text


@run
async def test_external_writer_cleanup_with_mixed_retention(e):
    import sqlite3
    from contextlib import closing

    from .replay_load_pilot import populate

    links = populate(e, 8, 2)
    async with hold_reader(
        e, ex.async_snapshot(e, "demo", before=29, replay={})
    ) as response:
        with closing(sqlite3.connect(e.root / "state.sqlite")) as db, db:
            db.execute(
                "UPDATE jobs SET body=json_set(body,'$.cleaned',json('true')) WHERE id=?",
                (f"{3:032x}",),
            )
    rows = response.result()["timeline"]
    assert len(rows) == 8
    for r in rows:
        if r["task_id"] == f"{3:032x}":
            assert r["output"] == {"status": "CLEANED"}
        else:
            assert r["output"]["ref"] == links[r["id"]]


@host
@run
async def test_cleanup_removes_restore_action_without_changing_event(e):
    from .test_decision_compare import FIRST
    from .test_decision_evidence import integrate
    from .test_decision_history import save

    save(e, FIRST)
    task = await integrate(e)
    page = await ex.async_snapshot(e, "demo", replay={})
    applied = next(r for r in page["timeline"] if r["event"] == "INTEGRATION_COMPLETED")
    assert applied["restorable"]
    async with hold_reader(e, ex.async_snapshot(e, "demo", replay={})) as response:
        expire(e, task["task_id"])
    item = next(r for r in response.result()["timeline"] if r["id"] == applied["id"])
    assert item["revision"] == applied["revision"] and not item.get("restorable")


def test_late_group_just_below_cursor_does_not_consume_scan_budget(e):
    e.register(e.cwd, "demo")
    task = synthetic_analysis(e, created=1)
    persist(e, task)
    e.emit("TASK_STARTED", task, at=10)
    event = e.emit("TASK_STARTED", task, at=7)
    model = lab(e, 7, "old")
    cursor = view(e, 11)["next_cursor"]
    with e.transaction():
        for n in range(10000):
            e.emit("TASK_STARTED", task, at=9)
            lab(e, 9, f"x-{n}")
    e.db.set_progress_handler(lambda: 1, 5000)
    try:
        frozen = view(e, token=cursor, limit=2)
    finally:
        e.db.set_progress_handler(None, 0)
    assert ids(frozen) == [event, model]
    assert not frozen["more"]


def test_per_stream_resume_skips_late_ranges_in_large_archives(e):
    from worker import lab_registry

    e.register(e.cwd, "demo")
    task = synthetic_analysis(e, created=1)
    persist(e, task)
    scope = lab_registry.scope(e, "demo")

    def burst(rows):
        e.db.executemany(
            "INSERT INTO events(project_id,timestamp,event_type) VALUES('demo',?,'UNSUPPORTED')",
            rows,
        )
        e.db.executemany(
            """INSERT INTO lab_history(scope,at,kind,id,version,status,digest)
          VALUES(?,?,'model','fixture',1,'CANDIDATE','')""",
            ((scope, at) for (at,) in rows),
        )

    with e.transaction():
        burst([(n + 100,) for n in range(12000)])
        original = lab(e, 3, "third")
        event = e.emit("TASK_STARTED", task, at=6)
        latest = lab(e, 10, "latest")
    page = view(e, 20, limit=1)
    assert ids(page) == [latest]
    with e.transaction():
        # Both sets of inserts precede the next unread row for their own
        # source but only the events fall in the gap above the merged head.
        items = [(i / 20000,) for i in range(1, 20001)]
        e.db.executemany(
            "INSERT INTO events(project_id,timestamp) VALUES('demo',?)",
            ((7 + f,) for (f,) in items),
        )
        e.db.executemany(
            """INSERT INTO lab_history(scope,at,kind,id,version,status,digest)
          VALUES(?,?,'model','late',1,'CANDIDATE','')""",
            ((scope, 4 + f) for (f,) in items),
        )
    e.db.set_progress_handler(lambda: 1, 6000)
    try:
        # A caller may change page size when resuming.
        older = view(e, token=page["next_cursor"], limit=4)
        again = view(e, token=older["page_cursor"], limit=1)
    finally:
        e.db.set_progress_handler(None, 0)
    assert ids(older) == [event, original] and not older["more"]
    assert ids(again) == [event] and again["more"]


@pytest.mark.parametrize("stream", ["EVENTS", "LAB"])
def test_distinct_late_inserts_have_bounded_cost_on_small_frozen_range(e, stream):
    from worker import history_window as hw

    ledger = getattr(hw, stream)
    table, scope, clock, key = ledger
    # Sparse, nonmonotone old IDs after a large gap. Only 80 ID positions.
    if ledger == hw.LAB:
        extra = ",kind,id,version,status,digest"
        values = ",'model','x',1,'CANDIDATE',''"
    else:
        extra = values = ""
    insert = f"INSERT INTO {table}({key},{scope},{clock}{extra}) VALUES (?,?,?{values})"
    base = 10**9
    high = base + 80
    with e.transaction():
        old = [
            (base + n, "other" if n % 4 == 0 else "demo", n * 19 % 29)
            for n in range(1, 81)
        ]
        e.db.executemany(insert, old)
        e.db.executemany(
            insert, ((high + n, "demo", 29 + n / 50000) for n in range(1, 40001))
        )
        e.db.executemany(
            insert, ((high + 40001 + n, "demo", n / 1000) for n in range(20000))
        )
    expected = sorted(((t, i) for i, s, t in old if s == "demo"), reverse=True)[:11]
    visited = []
    e.db.create_function("visit", 2, lambda i, k: visited.append((i, k)) or i)
    e.db.set_progress_handler(lambda: 1, 12000)
    try:
        rows = list(
            hw.rows(
                e.db,
                ledger,
                f"{clock},visit(h.{key},?)",
                ("fixture",),
                "demo",
                30,
                hw.MAX_KEY,
                11,
                high,
            )
        )
    finally:
        e.db.set_progress_handler(None, 0)
    assert [tuple(r) for r in rows] == expected
    assert sorted(visited) == sorted((i, "fixture") for _, i in expected)


def test_resume_preserves_last_sqlite_key_and_legacy_cursor(e):
    from worker import lab_registry

    e.register(e.cwd, "demo")
    old = lab(e, 8, "visible")
    latest = lab(e, 9, "first")
    e.db.execute(
        "UPDATE lab_history SET seq=? WHERE seq=? AND scope=?",
        (lab_replay.MAX_KEY, -old, lab_registry.scope(e, "demo")),
    )
    first = view(e, 10)
    assert ids(first) == [latest]
    cursor = lab_replay.resume(first["next_cursor"], None)
    assert ids(view(e, token=first["next_cursor"])) == [-lab_replay.MAX_KEY]
    cursor.pop("frontier")
    assert ids(view(e, token=lab_replay.cursor_for(cursor))) == [-lab_replay.MAX_KEY]


def test_hidden_frontier_does_not_skip_or_authorize_lab_objects(e):
    from worker import lab_registry, rag_reports

    e.register(e.cwd, "demo")
    older = lab(e, 3, "visible")
    scope = lab_registry.scope(e, "demo")
    digest = "a" * 64
    report = e.db.execute(
        """INSERT INTO lab_history(scope,at,kind,id,version,status,digest)
          VALUES(?,4,?,'restricted',1,'CANDIDATE',?)""",
        (scope, rag_reports.KIND, digest),
    ).lastrowid
    recent = lab(e, 5, "header")
    with patch.object(rag_reports, "binding", return_value=(scope, "b" * 64)):
        head = view(e, 10)
        assert ids(head) == [recent]
        assert ids(view(e, token=head["next_cursor"])) == [older]
        # An authorized projection stays live even when the time boundary is pinned.
        e.db.execute(
            "INSERT INTO lab_objects VALUES(?,?,?,?,?,?)",
            (
                scope,
                rag_reports.KIND,
                "restricted",
                1,
                digest,
                '{"policy":"' + "b" * 64 + '"}',
            ),
        )
        assert ids(view(e, token=head["next_cursor"])) == [-report]
        e.db.execute(
            "DELETE FROM lab_objects WHERE scope=? AND digest=?", (scope, digest)
        )
        assert ids(view(e, token=head["next_cursor"])) == [older]


def test_max_key_is_inclusive_at_start_and_source_change(e):
    from worker import lab_artifacts

    e.register(e.cwd, "demo")
    task = synthetic_analysis(e, created=1)
    persist(e, task)
    event = e.emit("TASK_STARTED", task, at=9)
    old = lab(e, 9, "tied")
    e.db.execute("UPDATE lab_history SET seq=? WHERE seq=?", (lab_replay.MAX_KEY, -old))
    first = view(e, 9)
    assert ids(first) == [event] and first["more"]
    assert ids(view(e, token=first["next_cursor"])) == [-lab_replay.MAX_KEY]
    assert [row["id"] for row in lab_artifacts.timeline(e, "demo", 9, 1)] == [
        -lab_replay.MAX_KEY
    ]
