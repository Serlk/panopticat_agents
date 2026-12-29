import asyncio
import fcntl
import json
import os
import random
import re
import shutil
import sqlite3
import time
from contextlib import ExitStack, asynccontextmanager, contextmanager

from .policy import require
from .routing_scope import BUCKET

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
    "APPLIED": {"APPLYING"},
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


class _LowScratchSpace(ValueError):
    """Defer optional work to preserve room for mandatory queue writes."""


class WriterBusy(RuntimeError):
    """SQLite could not immediately grant a writer in the current snapshot."""


def dependency_failed(task):
    return task["status"] in UNSATISFIED or bool(task.get("rollback"))


def dependency_ready(task):
    expected = "APPLIED" if task["kind"] == "task" else "COMPLETED"
    return task["status"] == expected and not task.get("rollback")


def sqlite_full(exc):
    return (
        isinstance(exc, sqlite3.Error)
        and getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
    )


def contended(exc):
    return getattr(exc, "sqlite_errorcode", 0) & 255 in (
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
    )


@contextmanager
def no_wait(e):
    """Synchronous section only. Preserve the caller's timeout across failures."""
    db = e.db
    require(not db.in_transaction, "unexpected enclosing transaction")
    timeout = db.execute("PRAGMA busy_timeout").fetchone()[0]
    db.execute("PRAGMA busy_timeout=0")
    try:
        yield
    finally:
        if db.in_transaction:
            db.rollback()
        db.execute(f"PRAGMA busy_timeout={int(timeout)}")


@contextmanager
def immediate_writer(e):
    """Keep the loop responsive if a second process already owns the writer."""
    try:
        with no_wait(e), e.transaction():
            yield
    except sqlite3.OperationalError as exc:
        if contended(exc):
            raise WriterBusy() from exc
        raise


async def wait_writer(e, acquire, *, clock=time.monotonic, preflight=None):
    # Match the ordinary wait budget. Never keep a database transaction
    # or a modified busy_timeout across a yield.
    limit = min(3, e.db.execute("PRAGMA busy_timeout").fetchone()[0] / 1000)
    deadline = clock() + limit
    delay = 0.025
    while True:
        # Keep Git and other slow external checks outside SQLite. If acquisition
        # loses a race, the previous external observation is no longer usable.
        if preflight is not None:
            await preflight()
        try:
            return acquire()
        except WriterBusy:
            left = deadline - clock()
            if left <= 0:
                raise
            await asyncio.sleep(min(left, delay, max(0.001, left / 2)))
            if clock() >= deadline:
                raise
            delay = min(delay * 2, 0.25)


@asynccontextmanager
async def bounded_writer(e, *, preflight=None):
    """Retry only BEGIN. The caller must not await inside the transaction."""
    with ExitStack() as stack:
        await wait_writer(
            e, lambda: stack.enter_context(immediate_writer(e)), preflight=preflight
        )
        e.assert_current()
        yield


def move(t, status, note=""):
    require(status in TRANSITIONS.get(t["status"], ()), "invalid state transition")
    t["status"] = status
    t["history"].append([time.time(), status, note])
    t["collected"] = False


from .events import Bus

# Only for projections that never use output receipts. Keep the original
# JSON for small records, where rebuilding the object costs more than decoding.
# SQLite accepts JSON5 in json_remove and can stop at an embedded NUL
# even in json_valid. Preserve malformed bytes for the strict Python reader.
_STRICT_TEXT = "typeof(body)='text' AND instr(CAST(body AS BLOB),x'00')=0"
SUMMARY_BODY = f"""CASE WHEN length(CAST(body AS BLOB))>8192
    AND json_valid(body) AND {_STRICT_TEXT}
    THEN json_remove(body,'$.outputs_v1') ELSE body END"""

# Invalid JSON must not prevent an existing database opening, or silently
# disappear from admission checks. Keep it in the index so decoding fails.
_STATUS = (
    "CASE WHEN json_valid(body) THEN json_extract(body, '$.status') ELSE 'INVALID' END"
)
_ACTIVE = f"{_STATUS} IN ('QUEUED', 'RUNNING', 'INVALID')"

_CATEGORY = "CASE WHEN json_valid(body) THEN json_extract(body, '$.category') END"
_OWNER = "CASE WHEN json_valid(body) THEN json_extract(body, '$.owner') END"
_TERMINAL = f"{_STATUS} IN ('FAILED','APPLIED','COMPLETED','REJECTED')"
_RUNNING = (
    f"SELECT rowid FROM jobs WHERE {_ACTIVE} AND {_STATUS} IN ('RUNNING','INVALID')"
)
# APPLYING must be reconciled, but cannot compete for an execution slot.
# Preserve a missing status as an error instead of silently ignoring it.
_RECOVERY_EXTRA = f"({_STATUS} IS NULL OR {_STATUS}='APPLYING' OR NOT ({_STRICT_TEXT}))"
_WAITING = f"{_STATUS}='WAITING_FOR_PROVIDER'"
_RETRY = (
    "CASE WHEN json_valid(body) THEN json_extract(body,'$.retry_id') IS NOT NULL END"
)
RETRY_LINKS = f"""
    SELECT id,json_extract(body,'$.retry_id') FROM jobs INDEXED BY jobs_retries
    WHERE project=? AND {_RETRY} LIMIT ?
"""
# A conservative superset of supervision.outcome() inputs, open concerns
# and their source rows. Python still verifies ratings, revisions and tests.
_EVIDENCE = """CASE WHEN json_valid(body) THEN (
    json_extract(body,'$.status') IN ('APPLIED','REJECTED','REVIEW_PENDING')
    OR json_extract(body,'$.rollback') IS NOT NULL
    OR json_extract(body,'$.operator_rating') IS NOT NULL
    OR json_extract(body,'$.codex_rating') IS NOT NULL
    OR json_extract(body,'$.advisory') IS NOT NULL
) ELSE 0 END"""


# Candidate superset only. A recorded rating can be stale. Let Python check
# its exact stamp. Completed analysis receipts can refer to any source id.
_SUPERVISION = f"""CASE WHEN json_valid(body) AND {_STRICT_TEXT} THEN
    json_type(body,'$.status') IS NOT 'text'
    OR json_extract(body,'$.status')='REVIEW_PENDING'
    OR (json_extract(body,'$.status')='COMPLETED' AND (
        json_type(body,'$.advisory.analysis') IS NOT NULL
        OR (json_extract(body,'$.kind') IN ('analyze','research')
            AND json_extract(body,'$.owner') IN ('kimi','strata'))
    ))
    ELSE 1 END"""
# IN keeps the temporary ordering set to integer rowids, not full job bodies.
SUPERVISION_ROWS = f"""SELECT rowid,id,project,body FROM jobs WHERE rowid IN
    (SELECT rowid FROM jobs WHERE {_SUPERVISION}) ORDER BY rowid DESC"""

# Optional indexes only. All queries retain their full predicates if SQLite
# falls back to the existing category/owner indexes or a sequential scan.
_ROUTING_INDEXES = {
    "jobs_scoped_terminal": f"CREATE INDEX jobs_scoped_terminal ON jobs(project,{_CATEGORY},{BUCKET}) WHERE {_TERMINAL} AND {BUCKET} IS NOT NULL",
    "jobs_scoped_owner": f"CREATE INDEX jobs_scoped_owner ON jobs(project,{_CATEGORY},{BUCKET},{_OWNER}) WHERE {BUCKET} IS NOT NULL",
    "jobs_supervision": f"CREATE INDEX jobs_supervision ON jobs(id) WHERE {_SUPERVISION}",
}
_START_ROWS = 8192
_START_BYTES = 16 * 1024**2
_FREE_RESERVE = 64 * 1024**2


def _scope_filter(scope):
    if not scope:
        return "1", ()
    match, args = scope.sql()
    return f"{BUCKET}=? AND ({match})", (scope.bucket(), *args)


class Store(Bus):
    def __init__(self, cfg, *, read_only=False, existing=False):
        existing = existing or read_only
        self.cfg = cfg
        self.root = cfg.state
        if not existing:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.root / "state.sqlite"
        root = self.root.stat()
        require(
            root.st_uid == os.getuid() and root.st_mode & 0o077 == 0,
            "private state required",
        )
        before = path.lstat() if existing or path.exists() else None
        self._root_identity = root
        self._db_identity = before
        if existing:
            self.assert_current()
        self.db = sqlite3.connect(
            path.as_uri() + ("?mode=ro" if read_only else "?mode=rw")
            if existing
            else path,
            uri=existing,
            timeout=3,
            isolation_level=None,
        )
        try:
            if before is None:
                self._db_identity = path.lstat()
            if existing:
                self.assert_current()
                self.db.row_factory = sqlite3.Row
                if read_only:
                    self.db.execute("PRAGMA query_only=ON")
                return
        except BaseException:
            self.db.close()
            raise
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS signals(id TEXT PRIMARY KEY,reason TEXT);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,project TEXT,body TEXT);
        CREATE INDEX IF NOT EXISTS jobs_by_project ON jobs(project);
        CREATE INDEX IF NOT EXISTS jobs_project_order ON jobs(project,id) WHERE id IS NOT NULL;
        CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY,n INTEGER);
        CREATE TABLE IF NOT EXISTS breaker(id INTEGER PRIMARY KEY,state TEXT,reason TEXT,since REAL,next REAL,failures INTEGER,probe TEXT,downtime REAL);
        INSERT OR IGNORE INTO breaker VALUES(1,'CLOSED','',0,0,0,'',0);
        """)
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_retries ON jobs(project,id) WHERE {_RETRY}"
        )
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_active ON jobs(id) WHERE {_ACTIVE}"
        )
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_recovery_extra ON jobs(id) WHERE {_RECOVERY_EXTRA}"
        )
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_recent ON jobs(project,{_CATEGORY}) WHERE {_TERMINAL}"
        )
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_by_owner ON jobs(project,{_CATEGORY},{_OWNER})"
        )
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_evidence ON jobs(project) WHERE {_EVIDENCE}"
        )
        self.db.execute(
            f"CREATE INDEX IF NOT EXISTS jobs_waiting ON jobs(id) WHERE {_WAITING}"
        )
        self.db.row_factory = sqlite3.Row
        self.schema()
        self._try_routing_indexes()

    def routing_index_status(self):
        found = dict(
            self.db.execute(
                "SELECT name,sql FROM main.sqlite_master WHERE name COLLATE NOCASE IN ("
                + ",".join("?" for _ in _ROUTING_INDEXES)
                + ")",
                tuple(_ROUTING_INDEXES),
            )
        )
        if any(_ROUTING_INDEXES.get(name) != sql for name, sql in found.items()):
            return "CONFLICT"
        return "READY" if len(found) == len(_ROUTING_INDEXES) else "DEFERRED"

    def _small_routing_history(self):
        # A covering index bounds the first probe even on very large databases.
        if self.db.execute(
            "SELECT 1 FROM jobs LIMIT 1 OFFSET ?", (_START_ROWS,)
        ).fetchone():
            return False
        if sqlite3.sqlite_version_info < (3, 43):
            return not self.db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone()
        # octet_length(column) reads SQLite record headers without materializing
        # multi-megabyte JSON. Only inspect the bodies after the row-count guard.
        return (
            self.db.execute(
                "SELECT coalesce(sum(octet_length(body)),0) FROM jobs"
            ).fetchone()[0]
            <= _START_BYTES
        )

    def check_scratch_space(self, extra=0):
        try:
            if shutil.disk_usage(self.root).free >= _FREE_RESERVE + extra:
                return
        except OSError:
            pass
        raise _LowScratchSpace("low disk")

    def _create_routing_indexes(self):
        require(self.db.in_transaction, "writer required")

        def used_pages():
            return (
                self.db.execute("PRAGMA page_count").fetchone()[0]
                - self.db.execute("PRAGMA freelist_count").fetchone()[0]
            )

        before = used_pages()
        for sql in _ROUTING_INDEXES.values():
            self.db.execute(
                sql.replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ", 1)
            )
        require(
            self.routing_index_status() == "READY",
            "unexpected routing index definition",
        )

        # Dirty pages may not yet be charged to disk. Estimate space for the
        # WAL frames and checkpoint, even if some pages have already spilled.
        # Allow metadata overhead. Other processes can still consume this space.
        pages = max(0, used_pages() - before) + 8
        page_size = self.db.execute("PRAGMA page_size").fetchone()[0]
        self.check_scratch_space(pages * (2 * page_size + 24) + 32)

    def _try_routing_indexes(self):
        if self.routing_index_status() != "DEFERRED":
            return
        try:
            self.check_scratch_space()
            with immediate_writer(self):
                if (
                    self.routing_index_status() == "DEFERRED"
                    and self._small_routing_history()
                ):
                    self._create_routing_indexes()
        except (WriterBusy, _LowScratchSpace):
            return
        except sqlite3.Error as exc:
            if not sqlite_full(exc):
                raise

    def build_routing_indexes(self):
        """Offline only. The maintenance client holds the service and resource locks."""
        from . import lab_backup

        with immediate_writer(self):
            self.assert_current()
            lab_backup.require_idle(self)
            require(
                not self.db.execute(
                    f"""SELECT 1 FROM jobs WHERE {_STATUS} IS NULL
                    OR {_STATUS} IN ('RUNNING','APPLYING','INVALID') OR NOT ({_STRICT_TEXT})
                    LIMIT 1"""
                ).fetchone(),
                "reconcile active work first",
            )
            state = self.routing_index_status()
            require(state != "CONFLICT", "unexpected routing index definition")
            if state == "READY":
                return
            self.check_scratch_space()
            self._create_routing_indexes()
            self.assert_current()

    def assert_current(self):
        """Refuse predictions from a handle stranded by a state restore."""
        path = self.root / "state.sqlite"
        root, current = self.root.lstat(), path.lstat()
        require(
            path.resolve(strict=True) == path
            and os.path.samestat(root, self._root_identity)
            and os.path.samestat(current, self._db_identity)
            and root.st_uid == current.st_uid == os.getuid()
            and root.st_mode & 0o077 == 0
            and current.st_nlink == 1
            and path.is_file(),
            "private database changed",
        )

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            # Deferred constraints and IO failures can leave a failed COMMIT
            # open. Never expose its provisional rows to the next request.
            if self.db.in_transaction:
                self.db.rollback()
            raise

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

    async def notify_test(self, event_type, **kwargs):
        """Secondary client notification only. TEST_COMPLETED is committed with the result."""
        require(
            event_type in {"TOOL_COMPLETED", "PROVIDER_CHANGED"},
            "unexpected notification",
        )
        try:
            async with bounded_writer(self):
                self.emit(event_type, **kwargs)
        except WriterBusy:
            # Telemetry cannot replace the verdict or mask a failed check.
            return False
        return True

    def count(self, key, n=1):
        self.db.execute(
            "INSERT INTO counters VALUES(?,?) ON CONFLICT(name) DO UPDATE SET n=n+excluded.n",
            (key, n),
        )

    def save(self, t):
        # A first enqueue or cancellation can publish events before there
        # are attempts or skill pins. Commit those events with the job too.
        if not self.db.in_transaction:
            with self.transaction():
                return self._persist_job(t)
        return self._persist_job(t)

    def _persist_job(self, t):
        old = self.db.execute(
            "SELECT body FROM jobs WHERE id=?", (t["task_id"],)
        ).fetchone()
        previous = json.loads(old[0]) if old else None
        profile = t.get("profile") or {}
        if profile.get("skill_versions"):
            from . import skill_release

            # Serialize both first publication and resumption with owner withdrawal.
            # Returning an integrated tree to its base executes no skill.
            if (
                not (
                    t.get("pending_rollback")
                    and t["status"] == "APPLYING"
                    and previous
                    and previous["status"] == "APPLIED"
                )
                and t["status"] not in skill_release.DRAINED
                and (not previous or previous["status"] in skill_release.DRAINED)
            ):
                skill_release.check_pins(self, t["project"], profile)
        self.changes(t, previous)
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

    def all(self, *, project=None):
        if project is None:
            rows = self.db.execute("SELECT body FROM jobs ORDER BY rowid DESC")
        else:
            rows = self.db.execute(
                "SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC", (project,)
            )
        return [json.loads(row[0]) for row in rows]

    def scheduling_jobs(self):
        # One snapshot of the active queue and ONLY its direct dependencies.
        # IN deduplicates shared dependencies and retains missing-id semantics.
        rows = self.db.execute(f"""
            SELECT body FROM jobs WHERE id IN (
                SELECT id FROM jobs WHERE {_ACTIVE}
                UNION ALL
                SELECT dep.value FROM jobs, json_each(
                    CASE WHEN {_STATUS}='QUEUED' THEN body END, '$.depends_on'
                ) dep WHERE {_ACTIVE}
            ) ORDER BY rowid DESC
        """)
        return [json.loads(row[0]) for row in rows]

    def _job_rows(self, selections, params=()):
        # One SQLite snapshot. IN deduplicates jobs present in multiple groups.
        # Row order changes on INSERT OR REPLACE even for equal timestamps.
        query = " UNION ALL ".join(selections)
        rows = self.db.execute(
            f"SELECT body FROM jobs WHERE rowid IN ({query}) ORDER BY rowid DESC",
            params,
        )
        return [json.loads(row[0]) for row in rows]

    def routing_jobs(self, project, category, *, scope=None):
        match, args = _scope_filter(scope)
        return self._job_rows(
            [
                # Keep the planner on the sparse active index even when nearly
                # the entire job history belongs to one project.
                _RUNNING + " AND CAST(project AS TEXT)=?",
                f"""SELECT seq FROM (
                SELECT rowid AS seq FROM jobs
                WHERE project=? AND {_CATEGORY}=? AND {_TERMINAL} AND ({match})
                ORDER BY rowid DESC LIMIT 6
            )""",
            ],
            (project, project, category, *args),
        )

    def provider_jobs(
        self, project, *, category=None, owners=(), adaptive=False, scope=None
    ):
        # Capacity is global. Penalties use the ten newest rows per provider.
        # Unclassified or unusually large adapter sets retain the full path.
        if category is None or len(owners) > 32:
            return self._job_rows(
                [_RUNNING, "SELECT rowid FROM jobs WHERE project=?"], (project,)
            )
        selections = [_RUNNING]
        params = []
        match, args = _scope_filter(scope)
        for owner in sorted(owners):
            selections.append(f"""SELECT seq FROM (
                SELECT rowid AS seq FROM jobs
                WHERE project=? AND {_CATEGORY}=? AND {_OWNER}=? AND ({match})
                ORDER BY rowid DESC LIMIT 10
            )""")
            params.extend((project, category, owner, *args))
        if adaptive:
            # Never limit before outcome validation. Old ISSUES can still
            # refer to an open review of a different category.
            match, args = scope.sql(reviews=True) if scope else ("1", ())
            selections.append(
                f"SELECT rowid FROM jobs WHERE project=? AND {_EVIDENCE} AND ({match})"
            )
            params.extend((project, *args))
        return self._job_rows(selections, params)

    def rating_rows(self, project, scopes, limit):
        require(0 < len(scopes) <= 4, "rating scope required")
        filters = [scope.sql(reviews=True) for scope in scopes]
        match = " OR ".join(f"({expr})" for expr, _ in filters)
        args = [v for _, values in filters for v in values]
        return self.db.execute(
            f"SELECT id,body FROM jobs WHERE project=? AND {_EVIDENCE} AND ({match}) ORDER BY rowid DESC LIMIT ?",
            (project, *args, limit),
        )

    def strata_jobs(self, scope, category):
        # Include unsuccessful and pending trials even when no rating exists.
        match, args = _scope_filter(scope)
        return self._job_rows(
            [
                f"""SELECT rowid FROM jobs WHERE project=? AND {_CATEGORY}=?
              AND ({_EVIDENCE} OR CASE WHEN json_valid(body)
                  THEN json_extract(body,'$.strata_route')='TRIAL' END)
              AND ({match})"""
            ],
            (scope.project, category, *args),
        )

    def pending_integration_ids(self, after):
        # Sparse jobs_recovery_extra index. One extra id distinguishes the
        # last page so a transient failure can retry on the very next tick.
        rows = [
            row[0]
            for row in self.db.execute(
                f"""SELECT id FROM jobs WHERE {_RECOVERY_EXTRA}
                    AND id>? AND {_STATUS}='APPLYING'
                    ORDER BY id LIMIT 9""",
                (after,),
            )
        ]
        return rows[:8], rows[7] if len(rows) > 8 else ""

    def recovery_jobs(self):
        # A separate snapshot for each pass. Do not iterate a live cursor
        # while save() replaces rows and changes their rowid.
        rows = self._job_rows(
            [
                f"SELECT rowid FROM jobs WHERE {_ACTIVE}",
                f"SELECT rowid FROM jobs WHERE {_RECOVERY_EXTRA}",
            ]
        )
        for row in rows:
            require(
                isinstance(row, dict) and isinstance(row.get("status"), str),
                "invalid job state",
            )
        return rows

    def running_jobs(self):
        return self._job_rows([_RUNNING])

    def supervision_load(self):
        # Admission is global even if a project's grant has just expired.
        # Jobs with invalid JSON are deliberately kept by _RUNNING.
        return self._job_rows(
            [
                _RUNNING,
                f"""SELECT rowid FROM jobs WHERE {_ACTIVE} AND {_STATUS}='QUEUED'
                AND CASE WHEN json_valid(body) THEN json_type(body,'$.advisory') IS NOT NULL END""",
                f"""SELECT rowid FROM jobs WHERE {_WAITING}
                AND json_type(body,'$.advisory') IS NOT NULL""",
            ]
        )

    def provider_watch(self):
        return self._job_rows([_RUNNING, f"SELECT rowid FROM jobs WHERE {_WAITING}"])

    def availability(self, *, persist=True):
        b = dict(self.db.execute("SELECT * FROM breaker").fetchone())
        if b["state"] == "OPEN" and 0 < b["next"] <= time.time():
            if not persist:
                return b | {"state": "HALF_OPEN"}
            self.db.execute(
                "UPDATE breaker SET state='HALF_OPEN' WHERE state='OPEN' AND next>0 AND next<=?",
                (time.time(),),
            )
            b = dict(self.db.execute("SELECT * FROM breaker").fetchone())
        return b

    def permit(self, i):
        with self.transaction():
            return self.permit_locked(i)

    def permit_locked(self, i):
        require(self.db.in_transaction, "writer required")
        b = self.availability()
        if b["state"] == "CLOSED":
            return True
        if b["state"] == "HALF_OPEN" and not b["probe"]:
            self.db.execute("UPDATE breaker SET probe=?", (i,))
            return True
        return False

    def recovered(self, i):
        if not i:
            return
        with self.transaction():
            self.recovered_locked(i)

    def recovered_locked(self, i):
        require(self.db.in_transaction, "writer required")
        changed = self.db.execute(
            "UPDATE breaker SET state='CLOSED',reason='',downtime=downtime+?-since,since=0,next=0,failures=0,probe='' WHERE state='HALF_OPEN' AND probe=?",
            (time.time(), i),
        )
        if changed.rowcount:
            self.emit(
                "FALLBACK_RECOVERED",
                self.get(i)
                if self.db.execute("SELECT 1 FROM jobs WHERE id=?", (i,)).fetchone()
                else None,
            )

    def trip(self, f):
        with self.transaction():
            self.trip_locked(f)

    def trip_locked(self, f):
        require(self.db.in_transaction, "writer required")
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
