"""Optional best-effort triage. No job ownership, model prose or log forwarding."""

import asyncio
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field

from . import p100, task_outputs, trees
from .policy import require
from .store import WriterBusy

SETTING = "p100/automatic"
INTERVAL = 300
# The model sees only literals from this vocabulary, never matched text.
CODES = (
    "AssertionError",
    "SyntaxError",
    "TypeError",
    "NameError",
    "ValueError",
    "ImportError",
    "ModuleNotFoundError",
    "IndexError",
    "KeyError",
    "RuntimeError",
    "FileNotFoundError",
    "PermissionError",
    "TimeoutError",
    "Traceback",
    "permission denied",
    "not found",
    "no such file",
    "cannot find module",
    "undefined reference",
    "out of memory",
    "timed out",
    "connection refused",
    "fatal error",
    "exception",
    "panic",
    "failed",
    "error",
    "warning",
    "failure",
)
MATCH = re.compile(
    r"\b(" + "|".join(map(re.escape, CODES)) + r")\b", re.IGNORECASE | re.ASCII
)
LABELS = {s.lower(): s for s in CODES}
QUESTION = "Select up to four diagnostic lines most useful for identifying the initial failure. Prefer specific causes over cascaded failures."
SKIP = (
    KeyError,
    ValueError,
    OSError,
    TypeError,
    RuntimeError,
    sqlite3.Error,
    WriterBusy,
)


def configure(e, enabled):
    require(type(enabled) is bool, "boolean required")
    with e.transaction():
        if enabled:
            opts = e.providers.options("p100")
            require(
                opts["enabled"] and p100.installed(), "enabled guarded P100 required"
            )
        if e.providers.read(SETTING).get("enabled") is not enabled:
            epoch = e.emit(
                "P100_AUTOMATION_CHANGED", source="local", payload={"enabled": enabled}
            )
            e.providers.save(SETTING, enabled=enabled, epoch=epoch)
    return {"automatic_diagnostics": enabled}


def signals(text):
    rows = []
    for line, content in enumerate(text.splitlines(), 1):
        if match := MATCH.search(content):
            rows.append((line, LABELS[match[0].lower()]))
            if len(rows) == 24:
                break
    return rows


def latest(t):
    if t["status"] not in ("REVIEW_PENDING", "FAILED") or not t.get("result_revision"):
        return
    # A later passing check replaces a previous failure, even for the same digest.
    command = not t["tests"]
    n = t.get("artifact_count", 0) - 1 if command else len(t["tests"])
    if n < 0 or not t.get("outputs_v1"):
        return
    r = task_outputs.linked_record(t, command=command, number=n)
    if (
        r["exit"]
        and r["revision"] == t["result_revision"]
        and r["base_revision"] == t["base_revision"]
    ):
        return r


def key(t, r):
    return trees.digest(
        [
            "p100-diagnostic-v1",
            t["project"],
            t["task_id"],
            t["base_revision"],
            r["revision"],
            r["kind"],
            r["sha256"],
            r["event_id"],
        ]
    )


def hint(e, t):
    """Only attach a suggestion while that same failed check is current."""
    if not t.get("outputs_v1") or t["status"] not in ("REVIEW_PENDING", "FAILED"):
        return
    try:
        r = latest(t)
        if not r:
            return
        row = e.db.execute(
            "SELECT sanitized_payload FROM events WHERE dedupe=? AND task_id=? AND project_id=? AND source='p100' AND event_type='P100_DIAGNOSTIC'",
            ("p100-result:" + key(t, r), t["task_id"], t["project"]),
        ).fetchone()
        if row and p100.allowed(e, t["project"]):
            result = json.loads(row[0])
            if result["output_event"] == r["event_id"] and page(e, t, r):
                return result
    except SKIP:
        return


def page(e, t, r):
    out = task_outputs.read(
        e,
        t["task_id"],
        r["number"] if r["kind"] == "command" else -1,
        expected=task_outputs.reference(t, r),
    )
    require(out["status"] == "VERIFIED", "no verified output")
    return out["output"]


@dataclass
class Admission:
    engine: object
    task: dict
    record: dict
    epoch: int
    ticket: int | None = field(default=None, init=False)

    @staticmethod
    def runtime_key(runtime):
        # Bind the fixed client-side extraction contract. Never hash task input.
        return "p100-v1:" + trees.digest(
            ["signals-v1", CODES, MATCH.pattern, MATCH.flags, QUESTION, runtime]
        )

    @property
    def subject(self):
        # A local diagnostic belongs to the job, not the worker's session.
        return {k: self.task[k] for k in ("project", "task_id")}

    def check(self):
        e = self.engine
        now = task_outputs.authorized(e, self.task["task_id"])
        require(
            now["project"] == self.task["project"]
            and latest(now) == self.record
            and e.providers.read(SETTING).get("epoch") == self.epoch,
            "stale diagnosis",
        )

    def claim(self):
        e = self.engine
        with e.transaction():
            self.check()
            current = e.providers.read(SETTING)
            if not current.get("enabled") or current.get("until", 0) > time.time():
                return False
            from .usage import triage_binding

            self.ticket = e.emit(
                "P100_TRIAGE_STARTED",
                self.subject,
                source="p100",
                agent="p100",
                key="p100-claim:" + key(self.task, self.record),
                payload={"replay": {"binding": triage_binding(self.task)}},
            )
            if not self.ticket:
                return False
            # Reserve through the longest possible run, including client loss.
            e.providers.save(SETTING, until=time.time() + INTERVAL + 175)
            return True


async def triage(e, event, *, live_config=True):
    cfg = e.providers.read(SETTING)
    if (
        not cfg.get("enabled")
        or event["event_id"] <= cfg["epoch"]
        or cfg.get("until", 0) > time.time()
        or not e.daemon
        or e.closing
        or event["event_type"]
        not in ("REVIEW_REQUESTED", "TASK_FAILED", "TEST_COMPLETED")
    ):
        return
    pid = event["project_id"]
    if not pid or not p100.allowed(e, pid, automatic=True):
        return
    t = task_outputs.authorized(e, event["task_id"])
    require(t["project"] == pid, "wrong project")
    r = latest(t)
    if not r or r["event_id"] <= cfg["epoch"] or r["event_id"] > event["event_id"]:
        return
    if r["kind"] == "check" and event["event_id"] != r["event_id"]:
        return
    rows = signals(page(e, t, r))
    if len({code for _, code in rows}) < 2:
        return
    brief = p100.Brief(
        action="extract",
        question=QUESTION,
        lines=[f"Line {n}: {code}" for n, code in rows],
    )
    admission = Admission(e, t, r, cfg["epoch"])
    outcome = await p100._run(
        e, pid, brief, live_config=live_config, admission=admission
    )
    if outcome["status"] != "ok" or not outcome["indices"]:
        return
    with e.transaction():
        admission.check()
        if p100.allowed(e, pid, automatic=True) and page(e, t, r):
            e.emit(
                "P100_DIAGNOSTIC",
                admission.subject,
                source="p100",
                agent="p100",
                key="p100-result:" + key(t, r),
                payload={
                    "output_event": r["event_id"],
                    "kind": r["kind"],
                    "number": r["number"],
                    "lines": [rows[i - 1][0] for i in outcome["indices"]],
                    "label": outcome["label"],
                    "verified": False,
                },
            )


async def monitor(e):
    # Only new committed events. No catch-up burst after a restart or re-enable.
    cursor = e.db.execute("SELECT COALESCE(MAX(event_id),0) FROM events").fetchone()[0]
    while not e.closing:
        wake = e.event_wake()
        try:
            rows = e.db.execute(
                "SELECT event_id,project_id,task_id,event_type FROM events WHERE event_id>? ORDER BY event_id LIMIT 128",
                (cursor,),
            ).fetchall()
            for row in rows:
                cursor = row["event_id"]
                if row["event_type"] in (
                    "REVIEW_REQUESTED",
                    "TASK_FAILED",
                    "TEST_COMPLETED",
                ):
                    await triage(e, row)
            if rows:
                await asyncio.sleep(0)
                continue
        except SKIP:
            # This optional consumer cannot stop supervision or replay a request.
            await asyncio.sleep(1)
            continue
        try:
            await asyncio.wait_for(wake.wait(), 30)
        except TimeoutError:
            pass
