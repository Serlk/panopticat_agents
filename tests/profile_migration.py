"""Offline rehearsal on a private temporary SQLite copy, with aggregate output only."""

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from worker.engine import Engine
from worker.policy import load
from worker.profiles import effective, stored


def evidence(db):
    result = {}
    for table in (
        "registry",
        "jobs",
        "cards",
        "events",
        "options",
        "counters",
        "breaker",
        "quota_snapshots",
    ):
        digest = hashlib.sha256()
        count = 0
        for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            digest.update(json.dumps(tuple(row)).encode())
            count += 1
        result[table] = (count, digest.hexdigest())
    return result


def rehearse():
    os.umask(0o077)
    cfg = load()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp).resolve()
        src = sqlite3.connect(
            (cfg.state / "state.sqlite").as_uri() + "?mode=ro", uri=True
        )
        dst = sqlite3.connect(path / "state.sqlite")
        src.backup(dst)
        src.close()
        expected = evidence(dst)
        dst.close()
        for _ in range(2):
            engine = Engine(cfg.model_copy(update={"workspace_root": str(path)}))
            try:
                assert engine.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                assert evidence(engine.db) == expected
                for (pid,) in engine.db.execute("SELECT id FROM registry"):
                    effective(engine, stored(engine, pid)[1])
            finally:
                engine.db.close()
        print("Two migrations verified", {k: n for k, (n, _) in expected.items()})


if __name__ == "__main__":
    rehearse()
