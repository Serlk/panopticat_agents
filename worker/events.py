"""Small event records. No prompt, command line, reasoning, environment or transcript."""

import hashlib
import json
import re
import time
from pathlib import Path

from .policy import clean, require
from .store_types import settings_defaults

PHASE = {
    "WAITING_FOR_PROVIDER": "WAITING_FOR_PROVIDER",
    "QUEUED": "TASK_QUEUED",
    "RUNNING": "TASK_STARTED",
    "COMPLETED": "TASK_COMPLETED",
    "REVIEW_PENDING": "REVIEW_REQUESTED",
    "FAILED": "TASK_FAILED",
    "CANCELLED": "TASK_CANCELLED",
    "PROPOSAL_ACCEPTED": "PROPOSAL_ACCEPTED",
    "APPROVED": "REVIEW_APPROVED",
    "REJECTED": "REVIEW_REJECTED",
    "CHANGES_REQUESTED": "CHANGES_REQUESTED",
    "APPLIED": "INTEGRATION_COMPLETED",
    "APPLYING": "INTEGRATION_STARTED",
}


def tag(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:12] if value else None


def public(value, limit=1024):
    return re.sub(r"/(?:home|Users)/[^/\s]+", "~", clean(value, limit))


class Bus:
    def schema(self):
        from .atlas import SCHEMA

        self.db.executescript(SCHEMA)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS events(event_id INTEGER PRIMARY KEY AUTOINCREMENT,timestamp REAL,source TEXT,agent_id TEXT,session_id TEXT,project_id TEXT,task_id TEXT,event_type TEXT,severity TEXT,sanitized_payload TEXT,correlation_id TEXT,schema_version INTEGER,dedupe TEXT UNIQUE);
        CREATE INDEX IF NOT EXISTS rag_event_counts ON events(event_type,project_id) WHERE event_type='RAG_CONTEXT';
        CREATE TABLE IF NOT EXISTS registry(id TEXT PRIMARY KEY,root TEXT UNIQUE,info TEXT,archived INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS cards(id TEXT PRIMARY KEY,project TEXT NOT NULL,body TEXT NOT NULL,version INTEGER NOT NULL,job_id TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS memory_vectors(project TEXT,digest TEXT,vector BLOB,PRIMARY KEY(project,digest));
        CREATE TABLE IF NOT EXISTS memory_scans(project TEXT PRIMARY KEY,revision TEXT,at REAL,stamp TEXT);
        CREATE TABLE IF NOT EXISTS local_order(project TEXT PRIMARY KEY,signature TEXT NOT NULL,at REAL NOT NULL,result TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS order_decisions(id TEXT PRIMARY KEY,project TEXT NOT NULL,digest TEXT NOT NULL,card TEXT NOT NULL,kind TEXT NOT NULL,version INTEGER NOT NULL,previous TEXT,replacement TEXT,inverse TEXT UNIQUE,at REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS order_per_project ON order_decisions(project,at);
        CREATE TABLE IF NOT EXISTS quota_snapshots(provider TEXT PRIMARY KEY,body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS profiles(project TEXT,version INTEGER,body TEXT NOT NULL,at REAL,actor TEXT,PRIMARY KEY(project,version));
        CREATE TABLE IF NOT EXISTS active_sessions(sid TEXT PRIMARY KEY,project TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS admissions(project TEXT PRIMARY KEY,turn INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS options(id INTEGER PRIMARY KEY,config TEXT);
        CREATE TABLE IF NOT EXISTS units(unit TEXT PRIMARY KEY,task TEXT,started REAL);
        CREATE TABLE IF NOT EXISTS heartbeat(pid INTEGER PRIMARY KEY,at REAL);
        """)
        self.db.execute(
            "INSERT OR IGNORE INTO options VALUES(1,?)",
            (json.dumps(settings_defaults),),
        )

    def options(self):
        return json.loads(self.db.execute("SELECT config FROM options").fetchone()[0])

    def emit(
        self,
        kind,
        t=None,
        *,
        project=None,
        source="worker",
        agent=None,
        sid=None,
        level="info",
        payload=None,
        key=None,
        at=None,
    ):
        t = t or {}
        task = t.get("task_id")
        if not agent:
            agent = (t.get("owner", "kimi") + "-" + task[:8]) if task else source
        if (
            key
            and self.db.execute(
                "SELECT 1 FROM events WHERE dedupe=?", (key,)
            ).fetchone()
        ):
            return
        self.db.execute(
            "INSERT OR IGNORE INTO events VALUES(NULL,?,?,?,?,?,?,?,?,?,?,1,?)",
            (
                at or time.time(),
                source,
                agent,
                sid or tag(t.get("sid")),
                project or t.get("project"),
                task,
                kind,
                level,
                json.dumps(payload or {}, ensure_ascii=False),
                task or sid,
                key,
            ),
        )

    def changes(self, t, old):
        if not old and t["depends_on"]:
            waiting = [
                k
                for k in t["depends_on"]
                if self.get(k)["status"] not in ("APPLIED", "COMPLETED")
            ]
            if waiting:
                self.emit(
                    "PROJECT_BLOCKED",
                    t,
                    key=t["task_id"] + ":blocked",
                    payload={"dependencies": len(waiting)},
                )
        if not old:
            self.emit("TASK_CREATED", t, key=t["task_id"] + ":created", at=t["created"])
        start = len(old["history"]) if old else 0
        for n, (stamp, state, note) in enumerate(t["history"][start:], start):
            key = t["task_id"] + ":" + str(n)
            if state == "PROPOSAL_ACCEPTED":
                self.emit(
                    PHASE[state],
                    t,
                    source="control",
                    agent="operator",
                    at=stamp,
                    key=key,
                    payload={"status": state, "revision": t["result_revision"]},
                )
                continue
            self.emit(
                PHASE[state],
                t,
                at=stamp,
                key=key,
                level="error" if state == "FAILED" else "info",
                payload={"status": state, "reason": t.get("reason")},
            )
            if state == "RUNNING":
                self.emit("AGENT_STARTED", t, key=key + ":start")
            if state in ("COMPLETED", "FAILED", "CANCELLED"):
                self.emit("AGENT_IDLE", t, key=key + ":end")
            # providers.begin emits FALLBACK_ACTIVATED only on an actual transfer.
            if state == "FAILED" and (
                t.get("reason") in ("quota", "policy_or_empty_result")
                or str(t.get("reason")).startswith("snapshot_")
            ):
                self.emit(
                    "QUOTA_EXCEEDED" if t["reason"] == "quota" else "POLICY_WARNING",
                    t,
                    key=key + ":warning",
                    level="warning",
                )
            if state == "APPROVED" and (
                t["mode"] == "SAFE"
                or t.get("approved_policy", {}).get("confirm")
                or t.get("profile", {}).get("approval")
                or self.cfg.require_user_approval
                or self.project(t["project"]).require_user_approval
            ):
                self.emit("CONFIRMATION_REQUIRED", t, key=key + ":confirm")

    def events(self, after=0, limit=100, latest=False):
        rows = self.db.execute(
            "SELECT * FROM events WHERE event_id>? ORDER BY event_id "
            + ("DESC" if latest else "ASC")
            + " LIMIT ?",
            (after, limit),
        )
        result = []
        for row in rows:
            v = dict(row)
            v.pop("dedupe")
            v["sanitized_payload"] = json.loads(v["sanitized_payload"])
            result.append(v)
        return result

    def register(self, root, project=None, *, watch=False):
        root = Path(root).resolve()
        if (
            not root.is_dir()
            or (not watch and not (root / ".git").is_dir())
            or (root / ".git").is_symlink()
        ):
            return None
        row = self.db.execute(
            "SELECT id FROM registry WHERE root=?", (str(root),)
        ).fetchone()
        from . import cloud

        if row and (not project or row[0] == project):
            cloud.bind(self, row[0])
            return row[0]
        pid = project or "watch-" + tag(root)
        require(
            not self.db.execute(
                "SELECT id FROM registry WHERE id=?", (pid,)
            ).fetchone(),
            "registry identity conflict",
        )
        if row:
            with self.transaction():
                from .atlas import clear
                from .registry import migrate

                clear(self.db, row[0])

                migrate(self, row[0], project)
                self.db.execute("DELETE FROM memory_vectors WHERE project=?", (row[0],))
                self.db.execute("DELETE FROM memory_scans WHERE project=?", (row[0],))
                self.db.execute("DELETE FROM local_order WHERE project=?", (row[0],))
                self.db.execute(
                    "UPDATE order_decisions SET project=? WHERE project=?",
                    (project, row[0]),
                )
                self.db.execute(
                    "UPDATE registry SET id=? WHERE root=?", (project, str(root))
                )
                self.db.execute(
                    "UPDATE events SET project_id=? WHERE project_id=?",
                    (project, row[0]),
                )
                self.db.execute(
                    "UPDATE cards SET project=? WHERE project=?", (project, row[0])
                )
            cloud.bind(self, project)
            return project
        self.db.execute(
            "INSERT OR IGNORE INTO registry(id,root,info) VALUES(?,?,?)",
            (
                pid,
                str(root),
                json.dumps(
                    {
                        "name": public(root.name),
                        "description": "",
                        "goals": "",
                        "stage": "UNKNOWN",
                        "milestones": [],
                    }
                ),
            ),
        )
        self.emit("PROJECT_REGISTERED", project=pid, key="project:" + pid)
        cloud.bind(self, pid)
        return pid

    def archived(self, key):
        row = self.db.execute(
            "SELECT archived FROM registry WHERE id=?", (key,)
        ).fetchone()
        return bool(row and row[0])
