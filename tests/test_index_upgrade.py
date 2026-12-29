"""Upgrade a disposable WAL. No host administration, remote clients or real jobs."""

import os
import runpy
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worker import policy, routing_scope, store
from worker.engine import Engine
from worker.store import Store, WriterBusy

from .index_upgrade_pilot import NAMES, indexes, seed
from .test_routing_history import add, sample
from .test_routing_scope import rate_rows, recent
from .test_system import e as e  # noqa: PLC0414


def remove_indexes(e):
    for name in NAMES:
        e.db.execute("DROP INDEX " + name)
    assert e.routing_index_status() == "DEFERRED"


def rows(e):
    return list(e.db.execute("SELECT rowid,id,project,body FROM jobs ORDER BY rowid"))


@pytest.mark.parametrize("reason", ["rows", "bytes", "old_sqlite", "low_disk"])
def test_open_deferred_preserves_decisions_and_bytes(e, reason):
    t = sample(e)
    rate_rows(e)
    for i in range(10, 32):
        add(e, i, history_policy="previous", status="FAILED")

    def decisions(engine):
        return (
            engine.providers.choose(t),
            recent(engine),
            routing_scope.report(
                engine.cfg, "demo", routing_scope.permissions(engine, "demo")
            ),
        )

    choice, rule, ready = decisions(e)
    assert choice[0] == "kimi" and ready["indexes"] == "READY"
    before = rows(e)
    remove_indexes(e)
    guard = {
        "rows": patch.object(store, "_START_ROWS", 2),
        "bytes": patch.object(store, "_START_BYTES", 256),
        "old_sqlite": patch.object(sqlite3, "sqlite_version_info", (3, 42, 0)),
        "low_disk": patch.object(
            store.shutil, "disk_usage", return_value=SimpleNamespace(free=0)
        ),
    }[reason]
    with (
        guard,
        patch.object(Store, "_create_routing_indexes", side_effect=AssertionError),
    ):
        other = Store(e.cfg)
        with closing(other.db):
            assert other.routing_index_status() == "DEFERRED"
    selected, reason_now, deferred = decisions(e)
    assert (choice, rule, ready["samples"]) == (
        selected,
        reason_now,
        deferred["samples"],
    )
    assert deferred["indexes"] == "DEFERRED"
    with patch.object(Store, "all", side_effect=AssertionError):
        e.build_routing_indexes()
        e.build_routing_indexes()
    assert indexes(e.db) == len(NAMES) and before == rows(e)
    assert decisions(e)[:2] == (choice, rule)


def test_larger_upgrade_parallel_openers_and_readers(e):
    seed(e, store._START_ROWS + 1, 32)
    barrier = Barrier(3)

    def client():
        barrier.wait(5)
        opened = Engine(e.cfg, e.cwd)
        with closing(opened.db):
            return opened.routing_index_status()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(client) for _ in range(3)]
        assert [x.result(12) for x in futures] == ["DEFERRED"] * 3
    with closing(Store(e.cfg, read_only=True).db) as reader:
        reader.execute("BEGIN")
        assert indexes(reader) == 0
        e.build_routing_indexes()
        assert indexes(reader) == 0
        reader.commit()
        assert indexes(reader) == len(NAMES)
    assert e.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_second_index_interruption_rolls_back_both_then_resumes(e):
    seed(e, 200, 60)
    before = rows(e)

    def deny_second(operation, name, *_):
        if operation == sqlite3.SQLITE_CREATE_INDEX and name == NAMES[1]:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    e.db.set_authorizer(deny_second)
    try:
        with pytest.raises(sqlite3.DatabaseError) as err:
            e.build_routing_indexes()
        assert err.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
    finally:
        e.db.set_authorizer(None)
    assert not e.db.in_transaction and indexes(e.db) == 0
    e.db.execute(store._ROUTING_INDEXES[NAMES[0]])
    first = e.db.execute(
        "SELECT rootpage FROM sqlite_master WHERE name=?", (NAMES[0],)
    ).fetchone()[0]
    e.build_routing_indexes()
    assert e.routing_index_status() == "READY" and before == rows(e)
    assert (
        e.db.execute(
            "SELECT rootpage FROM sqlite_master WHERE name=?", (NAMES[0],)
        ).fetchone()[0]
        == first
    )


def test_progress_interrupt_never_leaves_half_upgrade(e):
    seed(e, 1500, 60)
    before = rows(e)
    stop = False

    def trace(sql):
        nonlocal stop
        stop = sql.startswith("CREATE INDEX") and NAMES[1] in sql

    e.db.set_trace_callback(trace)
    e.db.set_progress_handler(lambda: int(stop), 100)
    try:
        with pytest.raises(sqlite3.OperationalError) as err:
            e.build_routing_indexes()
        assert err.value.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT
    finally:
        e.db.set_trace_callback(None)
        e.db.set_progress_handler(None, 0)
    assert not e.db.in_transaction and indexes(e.db) == 0 and rows(e) == before
    e.build_routing_indexes()
    assert indexes(e.db) == len(NAMES)


def test_real_sqlite_full_then_reopen(e):
    seed(e, 2000, 150)
    db = e.db
    before = rows(e)
    old = db.execute("PRAGMA max_page_count").fetchone()[0]
    n = db.execute("PRAGMA page_count").fetchone()[0]
    db.execute(f"PRAGMA max_page_count={n}")
    try:
        with pytest.raises(sqlite3.OperationalError) as err:
            e.build_routing_indexes()
        assert err.value.sqlite_errorcode == sqlite3.SQLITE_FULL
        assert not db.in_transaction and not indexes(db)
        with patch.object(e, "_small_routing_history", return_value=True):
            e._try_routing_indexes()
        assert not db.in_transaction and not indexes(db)
        assert before == rows(e)
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        db.execute(f"PRAGMA max_page_count={old}")
    opened = Store(e.cfg)
    with closing(opened.db):
        if sqlite3.sqlite_version_info < (3, 43):
            opened.build_routing_indexes()
        assert opened.routing_index_status() == "READY" and rows(opened) == before


def test_busy_writer_is_not_delayed_or_interrupted(e):
    remove_indexes(e)
    client = Store(e.cfg, existing=True)
    with closing(client.db):
        with e.transaction():
            add(e, 1)
            client._try_routing_indexes()
            assert not client.db.in_transaction
            with pytest.raises(WriterBusy):
                client.build_routing_indexes()
            assert client.db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
            assert rows(client) == []
        client.build_routing_indexes()
        assert rows(e) == rows(client)


def test_unrecognized_index_never_overwritten(e):
    remove_indexes(e)
    e.db.execute("CREATE INDEX JOBS_SCOPED_OWNER ON jobs(id)")
    opened = Store(e.cfg)
    with closing(opened.db):
        assert opened.routing_index_status() == "CONFLICT"
        with pytest.raises(ValueError, match="unexpected routing"):
            opened.build_routing_indexes()
    assert not indexes(e.db)
    assert (
        e.db.execute("SELECT sql FROM sqlite_master WHERE name='JOBS_SCOPED_OWNER'")
        .fetchone()[0]
        .endswith("jobs(id)")
    )


def maintenance(e, home, *args, active=False):
    script = Path(__file__).resolve().parents[1] / "maintenance.py"
    old = os.umask(0o077)
    try:
        with (
            patch.object(sys, "argv", [str(script), "routing-indexes", *args]),
            patch.object(sys, "path", list(sys.path)),
            patch.object(Path, "home", return_value=home),
            patch.object(policy, "load", return_value=e.cfg),
            patch(
                "subprocess.run",
                return_value=SimpleNamespace(
                    stdout=b"active" if active else b"inactive"
                ),
            ) as check,
        ):
            with pytest.raises(SystemExit) as exit_code:
                runpy.run_path(str(script), run_name="__main__")
            assert exit_code.value.code == 0
            assert check.call_count == int(bool(args))
    finally:
        os.umask(old)


def test_command_requires_offline_exclusive_idle_and_checks_status(e, tmp_path, capsys):
    remove_indexes(e)
    maintenance(e, tmp_path, active=True)
    assert capsys.readouterr().out.strip() == "DEFERRED"
    assert not (tmp_path / ".local").exists()
    with pytest.raises(ValueError, match="usage"):
        maintenance(e, tmp_path, "build", "extra")
    with pytest.raises(ValueError, match="stop"):
        maintenance(e, tmp_path, "build", active=True)
    with e.lock("orchestrator"), pytest.raises(ValueError, match="busy"):
        maintenance(e, tmp_path, "build")
    add(e, 1, status="RUNNING")
    with pytest.raises(ValueError, match="reconcile active"):
        maintenance(e, tmp_path, "build")
    add(e, 1, status="APPLYING")
    with pytest.raises(ValueError, match="reconcile active"):
        maintenance(e, tmp_path, "build")
    add(e, 1)
    e.db.execute("INSERT INTO units VALUES('unit','task',0)")
    with pytest.raises(ValueError, match="reconcile local"):
        maintenance(e, tmp_path, "build")
    e.db.execute("DELETE FROM units")
    assert indexes(e.db) == 0
    with patch.object(Store, "all", side_effect=AssertionError):
        maintenance(e, tmp_path, "build")
    assert capsys.readouterr().out.strip() == "READY" and indexes(e.db) == len(NAMES)


def test_offline_low_disk_rollback_after_build(e):
    remove_indexes(e)
    with (
        patch.object(
            store.shutil,
            "disk_usage",
            side_effect=[
                SimpleNamespace(free=100 * 1024**2),
                SimpleNamespace(free=1024),
            ],
        ),
        pytest.raises(ValueError, match="low disk"),
    ):
        e.build_routing_indexes()
    assert indexes(e.db) == 0 and not e.db.in_transaction


def test_restart_after_writer_exit_and_real_offline_cli(e, tmp_path):
    """Terminate a real writer between DDL statements, then run only a private CLI."""
    import subprocess

    root = Path(__file__).resolve().parents[1]
    seed(e, 9000, 72)
    before = rows(e)
    script = """
import sys,os,sqlite3
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[1])
from worker.store import Store
store=Store(SimpleNamespace(state=Path(sys.argv[2])),existing=True)
store.db.execute("PRAGMA cache_size=8")
def trace(sql):
    if sql.startswith("CREATE INDEX") and "jobs_scoped_owner" in sql:
        os._exit(73)
store.db.set_trace_callback(trace)
store.build_routing_indexes()
"""
    home = tmp_path / "home"
    base = home / ".local/share/kimi-worker"
    tools = base / ".venv/bin"
    tools.mkdir(mode=0o700, parents=True)
    py = tools / "python"
    py.write_text('#!/bin/sh\nexec "$PILOT_PYTHON" -B "$@"\n')
    py.chmod(0o700)
    (base / "maintenance.py").symlink_to(root / "maintenance.py")
    ctl = tools / "systemctl"
    ctl.write_text('#!/bin/sh\n[ "$2" = show ] || exit 3\necho inactive\n')
    ctl.chmod(0o700)
    cfg = home / ".config/kimi-worker/config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        (root / "config.example.toml")
        .read_text()
        .replace("~/.local/state/kimi-worker", str(e.root))
    )
    env = {
        "PILOT_PYTHON": sys.executable,
        "HOME": str(home),
        "PATH": str(tools),
        "TEST_ISOLATION": "1",
    }
    result = subprocess.run(
        [sys.executable, "-IB", "-c", script, str(root), str(e.root)],
        check=False,
        cwd=tmp_path,
        env=env,
        timeout=20,
    )
    assert result.returncode == 73
    assert e.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert rows(e) == before and indexes(e.db) == 0

    def cli(*args):
        return subprocess.check_output(
            ["/bin/sh", str(root / "panopticat"), "routing-indexes", *args],
            cwd=tmp_path,
            env=env,
            timeout=25,
            text=True,
        ).strip()

    assert cli() == "DEFERRED"
    assert cli("build") == "READY"
    assert cli() == "READY" and indexes(e.db) == len(NAMES) and before == rows(e)


def test_commit_space_includes_buffered_wal_and_checkpoint(e):
    seed(e, 2500, 96)
    e.db.execute("PRAGMA cache_size=-8192")
    free = SimpleNamespace(free=store._FREE_RESERVE + 128 * 1024)
    with patch.object(store.shutil, "disk_usage", return_value=free):
        with pytest.raises(ValueError, match="low disk"):
            e.build_routing_indexes()
        assert indexes(e.db) == 0
        with patch.object(e, "_small_routing_history", return_value=True):
            e._try_routing_indexes()
        assert indexes(e.db) == 0 and not e.db.in_transaction
    e.build_routing_indexes()
    assert indexes(e.db) == len(NAMES)
