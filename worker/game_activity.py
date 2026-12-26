"""Read-only projection of registered tasks and optional trusted per-run observations."""

import json
import math
import re
import time

from . import context, profiles
from .events import public
from .game_map import PID

ID = re.compile(r"[A-Za-z0-9._-]{1,96}")
SHA = re.compile(r"[a-f0-9]{64}")
STATES = {
    "RUNNING",
    "FAILED",
    "CANCELLED",
    "REVIEW_PENDING",
    "CHANGES_REQUESTED",
    "COMPLETED",
    "HANDED_OFF",
    "APPROVED",
    "APPLIED",
    "REJECTED",
    "QUEUED",
}


def valid(value, rx=ID):
    return isinstance(value, str) and rx.fullmatch(value) is not None


def observed(events, m):
    """Only the orchestrator's typed status events can attest to an activation."""
    runs = {}
    sequence = {}
    for ev in events:
        if (
            ev.get("source") != "orchestrator"
            or ev.get("project_id") != PID
            or ev.get("schema_version") != 1
        ):
            continue
        p = ev.get("sanitized_payload")
        if not isinstance(p, dict):
            continue
        task, agent, run, rev = (
            ev.get("task_id"),
            ev.get("agent_id"),
            p.get("run_id"),
            p.get("revision"),
        )
        ts = ev.get("timestamp")
        if not (
            all(valid(x) for x in (task, agent, run))
            and valid(rev, SHA)
            and type(ts) in (float, int)
            and math.isfinite(ts)
            and ts > 0
        ):
            continue
        key = (task, run, agent)
        row = runs.get(key)
        kind = ev.get("event_type")
        seq = p.get("seq")
        if type(seq) is not int or seq <= sequence.get(key, 0):
            continue
        if kind == "RUN_OBSERVED":
            group = p.get("subsystem")
            deps = p.get("depends_on")
            provider = p.get("provider")
            state = p.get("state")
            start = p.get("started")
            if not (
                valid(group)
                and group in m["subsystems"]
                and isinstance(deps, list)
                and len(deps) <= 32
                and all(valid(i) and i != task for i in deps)
                and provider in ("codex", "kimi")
                and valid(state)
                and state in STATES
                and type(start) in (float, int)
                and 0 < start <= ts
            ):
                continue
            if row and (
                ts <= row["at"]
                or start != row["start"]
                or provider != row["provider"]
                or group != row["subsystem"]
            ):
                continue
            previous = row if row and row["revision"] == rev else {}
            runs[key] = {
                "task": task,
                "run": run,
                "agent": agent,
                "provider": provider,
                "start": start,
                "at": ts,
                "subsystem": group,
                "depends_on": deps,
                "state": state,
                "revision": rev,
                "skills": previous.get("skills", []),
                "test": previous.get("test"),
                "test_at": previous.get("test_at", 0),
                "evidence": previous.get("evidence"),
                "decision": previous.get("decision")
                if state in ("APPROVED", "APPLIED")
                else None,
                "authority": previous.get("authority")
                if state in ("APPROVED", "APPLIED")
                else None,
                "fallback": p.get("fallback") is True,
            }
            sequence[key] = seq
        elif row and rev == row["revision"] and ts >= row["at"]:
            if (
                kind == "SKILL_ACTIVATED"
                and valid(p.get("skill"))
                and p["skill"] in m["skills"]
                and p["skill"] not in row["skills"]
            ):
                row["skills"].append(p["skill"])
                sequence[key] = seq
            elif (
                kind == "RESULT_TESTED"
                and valid(p.get("test_id"))
                and type(p.get("exit")) is int
            ):
                row["test"] = p["test_id"] if p["exit"] == 0 else None
                sequence[key] = seq
                row["evidence"] = {"at": ts, "exit": p["exit"], "revision": rev}
                row["test_at"] = ts
                row["authority"] = None
                row["decision"] = None
            elif (
                kind == "RESULT_REVIEWED"
                and p.get("authority") == "codex"
                and row["test"]
                and row["test"] == p.get("test_id")
                and ts >= row["test_at"]
                and p.get("decision") in ("APPROVED", "REJECTED")
            ):
                sequence[key] = seq
                row["decision"] = p["decision"]
                row["authority"] = "Codex · Review Gate"
    for row in runs.values():
        if row["state"] in ("APPROVED", "APPLIED") and row["decision"] != "APPROVED":
            row["state"] = "REVIEW_UNVERIFIED"
    return list(runs.values())


def job(t, m):
    rev = t.get("result_revision")
    checks = [
        (i, x)
        for i, x in enumerate(t.get("tests", []))
        if valid(rev, SHA) and x.get("revision") == rev
    ]
    success = bool(checks and checks[-1][1].get("exit") == 0)
    accepted = (
        success
        and t["status"] in ("APPROVED", "APPLIED")
        and rev == t.get("approval") == t.get("tested") == t.get("reviewed")
    )
    state = t["status"]
    if state in ("APPROVED", "APPLIED") and not accepted:
        state = "REVIEW_UNVERIFIED"
    if state == "FAILED" and t["owner"] == "codex":
        state = "HANDED_OFF"
    return {
        "task": t["task_id"],
        "provider": t["owner"],
        "state": state,
        "start": next((h[0] for h in reversed(t["history"]) if h[1] == "RUNNING"), None)
        if state == "RUNNING"
        else None,
        "at": t["updated"],
        "run": None,
        "agent": None,
        "revision": rev,
        "subsystem": t.get("module") if t.get("module") in m["subsystems"] else None,
        "depends_on": t["depends_on"],
        "skills": [],
        "fallback": t["owner"] == "codex" and bool(t.get("reason")),
        "test": f"{t['task_id']}/tests/{checks[-1][0]}" if success else None,
        "evidence": {k: checks[-1][1].get(k) for k in ("at", "exit", "revision")}
        if checks
        else None,
        "decision": "APPROVED" if accepted else None,
        "authority": "Codex · Review Gate" if accepted else None,
    }


def project(e, m):
    rows = e.db.execute(
        """SELECT * FROM (SELECT * FROM events WHERE project_id=? AND source='orchestrator' AND event_type IN ('RUN_OBSERVED','RESULT_REVIEWED','RESULT_TESTED','SKILL_ACTIVATED') ORDER BY event_id DESC LIMIT 2000) ORDER BY event_id""",
        (PID,),
    )
    runs = observed(
        (
            dict(row) | {"sanitized_payload": json.loads(row["sanitized_payload"])}
            for row in rows
        ),
        m,
    )
    seen = {x["task"] for x in runs}
    for r in e.db.execute(
        "SELECT id,body FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT 200", (PID,)
    ):
        t = json.loads(r["body"])
        if t["project"] == PID and t["task_id"] == r["id"] and not t.get("cleaned"):
            current = job(t, m)
            if r["id"] in seen:
                matches = [
                    x
                    for x in runs
                    if x["task"] == r["id"]
                    and x["revision"] == current["revision"]
                    and x["provider"] == current["provider"]
                ]
                if matches:
                    latest = max(matches, key=lambda item: item["at"])
                    for name in ("run", "agent", "skills", "subsystem"):
                        current[name] = latest[name]
                runs = [x for x in runs if x["task"] != r["id"]]
            runs.append(current)
    for r in e.db.execute(
        "SELECT id,body FROM cards WHERE project=? AND job_id IS NULL ORDER BY rowid DESC LIMIT 200",
        (PID,),
    ):
        t = json.loads(r["body"])
        if t["source"] != "codex" or r["id"] in seen:
            continue
        state = t["status"]
        if state == "RUNNING" and time.time() - t["updated"] > 300:
            state = "STALE"
        runs.append(
            {
                "task": r["id"],
                "provider": "codex",
                "state": state,
                "start": t["created"],
                "at": t["updated"],
                "run": None,
                "agent": None,
                "revision": None,
                "subsystem": None,
                "depends_on": [],
                "skills": [],
                "test": None,
                "decision": None,
                "fallback": False,
            }
        )
    p = profiles.stored(e, PID)[1]
    available = context.skill_catalog(e, p)
    return {
        "runs": runs,
        "available": {
            "codex": [public(x) for x in available["codex"] + available["shared"]],
            "kimi": [],
        },
    }
