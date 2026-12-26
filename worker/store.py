import fcntl
import json
import os
import random
import re
import sqlite3
import time
from contextlib import contextmanager

from .policy import require

UNSATISFIED = {"FAILED", "CANCELLED", "REJECTED", "PROPOSAL_ACCEPTED"}
FINAL = UNSATISFIED | {"APPLIED"}
READY = FINAL | {"WAITING_FOR_PROVIDER", "COMPLETED", "REVIEW_PENDING", "APPROVED"}
TRANSITIONS = {
    "CREATED": {"QUEUED"},
    "QUEUED": {"RUNNING", "CANCELLED", "FAILED"},
    "RUNNING": {"COMPLETED", "CANCELLED", "FAILED"},
    "COMPLETED": {"REVIEW_PENDING", "CHANGES_REQUESTED", "REJECTED"},
    "REVIEW_PENDING": {
        "PROPOSAL_ACCEPTED",
        "APPROVED",
        "REJECTED",
        "CHANGES_REQUESTED",
        "FAILED",
    },
    "CHANGES_REQUESTED": {"QUEUED", "REVIEW_PENDING", "REJECTED", "FAILED"},
    "FAILED": {"CHANGES_REQUESTED", "REJECTED"},
    "APPROVED": {"APPLYING", "REVIEW_PENDING", "REJECTED"},
    "APPLYING": {"APPLIED", "REVIEW_PENDING", "FAILED"},
}


for source in ("QUEUED", "RUNNING", "CHANGES_REQUESTED"):
    TRANSITIONS[source].add("WAITING_FOR_PROVIDER")
TRANSITIONS["WAITING_FOR_PROVIDER"] = {
    "QUEUED",
    "CANCELLED",
    "CHANGES_REQUESTED",
    "REJECTED",
    "FAILED",
}


def move(t, status, note=""):
    require(status in TRANSITIONS.get(t["status"], ()), "invalid state transition")
    t["status"] = status
    t["history"].append([time.time(), status, note])
    t["collected"] = False


from .events import Bus


class Store(Bus):
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.state
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        require(
            self.root.stat().st_uid == os.getuid()
            and self.root.stat().st_mode & 0o077 == 0,
            "private state required",
        )
        self.db = sqlite3.connect(
            self.root / "state.sqlite", timeout=3, isolation_level=None
        )
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS signals(id TEXT PRIMARY KEY,reason TEXT);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,project TEXT,body TEXT);
        CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY,n INTEGER);
        CREATE TABLE IF NOT EXISTS breaker(id INTEGER PRIMARY KEY,state TEXT,reason TEXT,since REAL,next REAL,failures INTEGER,probe TEXT,downtime REAL);
        INSERT OR IGNORE INTO breaker VALUES(1,'CLOSED','',0,0,0,'',0);
        """)
        self.db.row_factory = sqlite3.Row
        self.schema()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    @contextmanager
    def lock(self, key, shared=False):
        require(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", key), "invalid lock key")
        with (self.root / ("lock-" + key)).open("a") as f:
            try:
                fcntl.flock(
                    f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
                )
            except BlockingIOError:
                raise ValueError("busy")
            yield

    def count(self, key, n=1):
        self.db.execute(
            "INSERT INTO counters VALUES(?,?) ON CONFLICT(name) DO UPDATE SET n=n+excluded.n",
            (key, n),
        )

    def save(self, t):
        old = self.db.execute(
            "SELECT body FROM jobs WHERE id=?", (t["task_id"],)
        ).fetchone()
        self.changes(t, json.loads(old[0]) if old else None)
        t["updated"] = time.time()
        self.db.execute(
            "INSERT OR REPLACE INTO jobs VALUES(?,?,?)",
            (t["task_id"], t["project"], json.dumps(t)),
        )
        return t

    def get(self, i):
        row = self.db.execute("SELECT body FROM jobs WHERE id=?", (i,)).fetchone()
        require(row, "unknown task")
        return json.loads(row[0])

    def all(self):
        return [
            json.loads(row[0])
            for row in self.db.execute("SELECT body FROM jobs ORDER BY rowid DESC")
        ]

    def availability(self):
        b = dict(self.db.execute("SELECT * FROM breaker").fetchone())
        if b["state"] == "OPEN" and b["next"] and time.time() >= b["next"]:
            self.db.execute(
                "UPDATE breaker SET state='HALF_OPEN' WHERE state='OPEN' AND next>0 AND next<=?",
                (time.time(),),
            )
            b = dict(self.db.execute("SELECT * FROM breaker").fetchone())
        return b

    def permit(self, i):
        with self.transaction():
            b = self.availability()
            if b["state"] == "CLOSED":
                return True
            if b["state"] == "HALF_OPEN" and not b["probe"]:
                self.db.execute("UPDATE breaker SET probe=?", (i,))
                return True
            return False

    def recovered(self, i):
        if self.availability()["probe"] == i:
            self.emit(
                "FALLBACK_RECOVERED",
                self.get(i)
                if self.db.execute("SELECT 1 FROM jobs WHERE id=?", (i,)).fetchone()
                else None,
            )
        self.db.execute(
            "UPDATE breaker SET state='CLOSED',reason='',downtime=downtime+?-since,since=0,next=0,failures=0,probe='' WHERE state='HALF_OPEN' AND probe=?",
            (time.time(), i),
        )

    def trip(self, f):
        with self.transaction():
            b = self.availability()
            now = time.time()
            if b["state"] == "OPEN" and (
                b["reason"] == "auth" or (b["reason"] == "quota" and f.reason != "auth")
            ):
                return
            delay = (
                self.cfg.quota_cooldown
                if f.reason == "quota"
                else min(1800, self.cfg.retry_base * 2 ** min(10, b["failures"]))
                * random.uniform(0.8, 1.2)
            )
            until = 0 if f.reason == "auth" else (f.until or now + delay)
            self.db.execute(
                "UPDATE breaker SET state='OPEN',reason=?,since=?,next=?,failures=failures+1,probe=''",
                (f.reason, b["since"] or now, until),
            )

    def auth_restored(self):
        self.db.execute(
            "UPDATE breaker SET state='HALF_OPEN',probe='',next=? WHERE reason='auth' AND state='OPEN'",
            (time.time(),),
        )
