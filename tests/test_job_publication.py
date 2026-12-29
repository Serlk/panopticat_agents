"""Existing jobs with no provider attempt must also have an atomic history."""

import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from .test_system import e as e  # noqa: PLC0414


def queued():
    return {
        "task_id": "a" * 32,
        "project": "demo",
        "status": "QUEUED",
        "created": 10,
        "depends_on": [],
        "history": [[11, "QUEUED", "fixture"]],
    }


def read(db):
    return tuple(
        db.execute(
            """SELECT (SELECT COUNT(*) FROM jobs), (SELECT COUNT(*) FROM events),
                  (SELECT json_extract(body,'$.status') FROM jobs LIMIT 1)"""
        ).fetchone()
    )


def test_no_half_publication_to_concurrent_readers(e):
    original = e.changes
    with closing(
        sqlite3.connect((e.root / "state.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as reader:

        def inspect(job, old):
            original(job, old)
            assert read(reader) == (0, 0, None)

        with patch.object(e, "changes", inspect):
            e.save(queued())
        assert read(reader) == (1, 2, "QUEUED")


@pytest.mark.parametrize("existing", [False, True])
def test_failed_job_write_cannot_leave_or_consume_event_keys(e, existing):
    t = queued()
    if existing:
        e.save(t)
        t["status"] = "CANCELLED"
        t["history"].append([12, "CANCELLED", "fixture"])
    before = read(e.db)
    e.db.execute("""CREATE TEMP TRIGGER fail_save BEFORE INSERT ON jobs
                    BEGIN SELECT RAISE(ABORT,'fixture failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="fixture failure"):
        e.save(t)
    assert not e.db.in_transaction and read(e.db) == before
    e.db.execute("DROP TRIGGER fail_save")
    e.save(t)
    e.save(t)
    assert read(e.db) == (1, 4 if existing else 2, t["status"])


def test_outer_transaction_controls_rollback(e):
    with pytest.raises(RuntimeError, match="rollback fixture"), e.transaction():
        e.save(queued())
        assert read(e.db) == (1, 2, "QUEUED")
        raise RuntimeError("rollback fixture")
    assert read(e.db) == (0, 0, None)
