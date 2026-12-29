"""Parity, migration and efficiency checks on synthetic corpora only."""

import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worker import (
    atlas,
    briefing,
    knowledge_socket,
    local_order,
    memory,
    postings,
    query_stats,
    vector_map,
)

from .test_atlas import setup
from .test_file_view import commit
from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def test_postings_migration_parity_and_rowid_reuse():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(atlas.SCHEMA)
    e = SimpleNamespace(db=db)

    def insert(pid, path, word):
        db.execute(
            "INSERT INTO rag_units VALUES(?,?,0,'code',1,2,?,'[]',?,'d',NULL)",
            (pid, path, word, json.dumps(sorted(atlas.keywords(word)))),
        )

    for i in range(260):
        insert("demo", f"unit{i}.py", "трение torque" if i % 7 else "queue retry")
    insert("foreign", "forbidden.py", "queue")

    def lookup(q):
        return [
            (r["path"], r["line"])
            for r in briefing.stored(e, "demo", atlas.keywords(q), key=q)
        ]

    queries = [
        "queue",
        "трение",
        "retry torque",
        "unit31.py",
        "unit00077.py",
        "ключ",
        "quote ' OR *",
        "queue retry",
    ]
    baseline = [lookup(x) for x in queries]
    db.commit()
    postings.initialize(db)
    if (
        sqlite3.sqlite_version_info < (3, 43)
        or not db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[
            0
        ]
    ):
        pytest.skip("FTS5 with contentless-delete not installed")
    assert postings.available(db)
    postings.initialize(db)
    assert baseline == [lookup(x) for x in queries]
    assert len(lookup("queue")) == 38
    db.execute("DELETE FROM rag_units")
    insert("demo", "new.py", "motor")
    assert not lookup("queue") and not lookup("трение")
    assert lookup("motor") == [("new.py", 1)]
    db.execute(
        "UPDATE rag_units SET keywords=?", (json.dumps(list(atlas.keywords("cart"))),)
    )
    assert lookup("cart") == [("new.py", 1)]
    assert not lookup("motor alias")
    db.commit()
    db.execute("DELETE FROM rag_units")
    db.rollback()
    assert lookup("cart") == [("new.py", 1)]


@host
@run
async def test_file_coverage_and_no_warm_query_replay(e):
    setup(e)
    (e.cwd / "aaa.py").write_text(
        "".join(f"def alpha_{i}(): return {i}\n" for i in range(50))
    )
    for i in range(22):
        (e.cwd / f"unit_{i}.py").write_text(f"def bravo_{i}(): return 42")
    (e.cwd / "architecture.md").write_text(
        "# retry policy\nWhen the queue fails, retry once"
    )
    commit(e.cwd)
    await atlas.refresh(e, "demo")
    old = e.db.execute(
        "SELECT COUNT(DISTINCT path) FROM (SELECT path FROM rag_units ORDER BY rowid LIMIT 24)"
    ).fetchone()[0]
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as enc,
    ):
        assert await atlas.fill(e, "demo") == 24
        covered = e.db.execute(
            "SELECT COUNT(DISTINCT path) FROM rag_units WHERE length(vector)=1024"
        ).fetchone()[0]
        assert covered == 24 and old < covered
        assert e.db.execute(
            "select 1 from rag_units where kind='architecture' and vector is not null"
        ).fetchone()
        one = await vector_map.view(e, "demo", "query XYZ")
        two = await vector_map.view(e, "demo", "query XYZ")
        assert (
            one["mode"] == "NPU"
            and two["mode"] == "CACHE"
            and one["points"] == two["points"]
        )
        assert enc.await_count == 2 and "XYZ" not in repr(e.query_vectors)
        (e.cwd / "app.py").write_text("def changed(): pass")
        commit(e.cwd)
        assert (await vector_map.view(e, "demo", "query XYZ"))["status"] == "PENDING"
        await atlas.refresh(e, "demo")
        assert (await vector_map.view(e, "demo", "query XYZ"))["mode"] == "NPU"
        assert enc.await_count == 3


@host
@run
async def test_launcher_and_scope_cache(e):
    setup(e)
    req = memory.Search(query="brakes")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=fake) as enc,
    ):
        a = await memory.search(e, "demo", req)
        b = await memory.search(e, "demo", req)
        assert a["mode"] == "NPU" and b["mode"] == "CACHE"
        assert a["untrusted_matches"] == b["untrusted_matches"]
        assert enc.await_count == 1
        await memory.search(e, "demo", req, background=True)
        await knowledge_socket.answer(e, {"version": 1, "list": ""})
        assert not query_stats.rows(e)
        await knowledge_socket.answer(
            e,
            {
                "version": 1,
                "search": {
                    "project": "demo",
                    "query": "brakes",
                    "working": False,
                    "semantic": True,
                },
            },
        )
        assert query_stats.rows(e)[0]["surface"] == "launcher"
        assert enc.await_count == 2
