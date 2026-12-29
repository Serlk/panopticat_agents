"""Local Codex session telemetry. No provider, prompt or orchestration RPC."""

import asyncio
import hashlib
import json
import sqlite3
import time
from typing import Literal

from fastapi import HTTPException, Query, Request

from . import codex_history as history
from . import codex_pressure as pressure
from . import profiles, registry
from .monitor_history import identity, offload

EMPTY = dict.fromkeys(
    (
        "available",
        "swap_total",
        "swap_free",
        "zram_capacity",
        "zram_used",
        "psi_some",
        "psi_full",
        "oom_delta",
        "oom_scope",
    )
)


class Monitor:
    def __init__(self, e, collector=None):
        if collector is None:
            from .codex_proc import Collector

            collector = Collector()
        self.collector = collector
        self.path = e.root / "state.sqlite"
        self.pin = identity(self.path)
        e.db.executescript(history.SCHEMA)
        pressure.clear_external(e)
        pref = e.db.execute("SELECT body FROM cm_config WHERE singleton=1").fetchone()
        try:
            self.settings = (
                pressure.Settings.model_validate_json(pref[0])
                if pref
                else pressure.Settings()
            )
        except ValueError:
            # Unknown or damaged configuration must never enable collection or admission.
            self.settings = pressure.Settings(enabled=False)
        self.pressure = pressure.Pressure()
        self.system = EMPTY
        self.at = None
        self.error = None
        self.partial = False
        self.tree_incomplete = False
        self.tracks = {}
        self.links = {}
        self.rows = {}
        self.active = set()
        self.polling = False
        self.wake = asyncio.Event()
        self.notices = {}
        self.system_events = {}
        self.next_cleanup = 0
        for key, ended, body in e.db.execute(
            "SELECT id,ended,body FROM cm_sessions WHERE at>=? ORDER BY at DESC LIMIT ?",
            (time.time() - 7 * history.DAY, history.MAX_ROWS),
        ):
            try:
                row = json.loads(body)
                if row["id"] != self.key(
                    row["process_id"], row["project"], row["session"]
                ):
                    continue
            except (TypeError, KeyError, ValueError):
                continue
            row["ended"] = ended
            self.rows[key] = row
            if ended is None:
                self.active.add(key)
                if row["project"]:
                    self.links[row["process_id"]] = (
                        row["project"],
                        row["session"],
                        row["task"],
                        "unknown",
                    )
                track = self.tracks[key] = history.Track()
                track.previous_sample = True
                track.last_ok = row["last_ok"]
                track.active = dict.fromkeys(row["alerts"], row["at"])
                if "critical" in track.active:
                    track.active["high"] = row["at"]

    def bind(self, peer, project, sid, card, event):
        # Only the kernel peer's checked ancestry can select a client. Never
        # accept a PID from an IPC message. Missing hooks cannot prove idleness.
        if not self.settings.enabled or not sid or not peer:
            return
        try:
            key = self.collector.ancestor(peer)
        except (ValueError, OSError):
            return
        if not key:
            return
        if key not in self.links and len(self.links) >= history.MAX_ROWS:
            return
        old = self.links.get(key)
        activity = "unknown"
        task = None
        if card and card.get("session") == sid and card.get("project") == project:
            task = card["task_id"]
            if card["status"] == "RUNNING":
                activity = "active"
            elif event in ("TURN_COMPLETED", "INTERRUPTED", "TASK_FAILED") and card[
                "status"
            ] in ("COMPLETED", "CANCELLED", "FAILED"):
                activity = "idle"
        if event in ("TURN_STARTED", "TOOL_STARTED", "AGENT_STARTED"):
            activity = "active"
        self.links[key] = (project, sid, task, activity)
        if old != self.links[key] or activity != "idle":
            # A complete turn can happen between two samples.
            track = self.tracks.get(self.key(key, project, sid))
            if track:
                track.idle_since = None

    @staticmethod
    def key(process, project, sid):
        return hashlib.sha256(json.dumps([process, project, sid]).encode()).hexdigest()[
            :32
        ]

    def annotate(self, raw, units, busy):
        row = dict(raw)
        proc = row["id"]
        unit = row.pop("unit", None)
        working = row.pop("working", True)
        project, sid, task, activity = self.links.get(
            proc, (None, None, None, "unknown")
        )
        if unit in units:
            project, task = units[unit]
            sid, activity = None, "active"
        if project and project in busy:
            activity = "active"
        if working or row.get("error"):
            activity = "active" if working else "unknown"
        row.update(
            id=self.key(proc, project, sid),
            process_id=proc,
            project=project,
            session=sid,
            task=task,
            activity=activity,
        )
        return row

    def _sample(self):
        sample = self.collector.sample()
        with history.connection(self.path, self.pin, "ro") as db:
            units = {
                unit: (project, task)
                for unit, project, task in db.execute("""
                SELECT u.unit,j.project,u.task FROM units u JOIN jobs j ON j.id=u.task
                WHERE json_extract(j.body,'$.status')='RUNNING'
                AND json_extract(j.body,'$.owner')='codex'""")
            }
            busy = {
                r[0]
                for r in db.execute("""
                SELECT DISTINCT project FROM jobs WHERE json_extract(body,'$.status') IN ('RUNNING','APPLYING')
                UNION SELECT DISTINCT project FROM cards WHERE json_extract(body,'$.status')='RUNNING'
                UNION SELECT DISTINCT project FROM lab_runs WHERE status IN ('VALIDATING','RUNNING','EVALUATING','CHECKPOINTING')""")
            }
        return sample, units, busy

    async def poll(self, e, *, wall=None, mono=None):
        if self.polling:
            return
        if not self.settings.enabled:
            now = time.time() if wall is None else wall
            if now >= self.next_cleanup:
                await offload(history.expire, self.path, self.pin, now)
                self.next_cleanup = now + 3600
                self.rows = {
                    k: r
                    for k, r in self.rows.items()
                    if r["at"] >= now - 7 * history.DAY
                }
                self.active.intersection_update(self.rows)
                self.links = {
                    r["process_id"]: (r["project"], r["session"], r["task"], "unknown")
                    for r in self.rows.values()
                    if r["project"] and r["ended"] is None
                }
            return
        self.polling = True
        cfg = self.settings
        try:
            prior = self.links.copy()
            sample, units, busy = await offload(self._sample)
            if cfg is not self.settings:
                return
            at = time.time() if wall is None else wall
            now = time.monotonic() if mono is None else mono
            previous_level = self.pressure.level
            self.pressure.observe(sample["system"].get("available"), now, cfg)
            if cfg.enabled and cfg.guard and (self.pressure.level or previous_level):
                pressure.publish(e, cfg, self.pressure)
            if cfg.notify and self.pressure.level != previous_level:
                self.system_events.clear()
                if self.pressure.level:
                    self.system_events["pressure" + str(self.pressure.level)] = at
            self.system = {**EMPTY, **sample["system"]}
            self.at = at
            self.error = None
            self.partial = sample["partial"] or len(sample["rows"]) > history.MAX_ROWS
            self.tree_incomplete = (
                sample.get("tree_incomplete", False)
                or len(sample["rows"]) > history.MAX_ROWS
            )
            busy.update(e.reserved.values())
            rows, records = [], []
            seen = set()
            for raw in sample["rows"][: history.MAX_ROWS]:
                seen.add(raw["id"])
                row = self.annotate(raw, units, busy)
                if row["activity"] == "idle" and self.tree_incomplete:
                    row["activity"] = "unknown"
                key = row["id"]
                track = self.tracks.setdefault(key, history.Track())
                old = set(track.active)
                records.append(track.record(row, at, cfg))
                self.rows[key] = row
                rows.append(row)
                for code in set(row["alerts"]) - old:
                    if cfg.notify:
                        self.notices[key, code] = at
            current = {row["id"] for row in rows}
            ended = self.active - current
            for key in ended:
                self.rows[key]["ended"] = at
                self.tracks.pop(key, None)
            self.active = current
            self.notices = {
                k: v
                for k, v in self.notices.items()
                if k[0] in current and v >= at - 90
            }
            self.links = {
                key: v
                for key, v in self.links.items()
                if key in seen or prior.get(key) != v
            }
            closed = sorted(
                (r for r in self.rows.values() if r["ended"] is not None),
                key=lambda r: r["at"],
                reverse=True,
            )
            for i, r in enumerate(closed):
                if (
                    i + len(current) >= history.MAX_ROWS
                    or r["at"] < at - 7 * history.DAY
                ):
                    del self.rows[r["id"]]
            await offload(
                history.save, self.path, self.pin, at, self.system, rows, records, ended
            )
        except (sqlite3.Error, OSError, ValueError, RuntimeError, KeyError, TypeError):
            self.error = "sample_unavailable"
        finally:
            self.polling = False

    def change(self, e, settings):
        previous = self.settings
        current = self.pressure
        if not settings.enabled or any(
            getattr(settings, k) != getattr(previous, k)
            for k in (
                "low_mib",
                "severe_mib",
                "release_mib",
                "recover_mib",
                "enter_s",
                "exit_s",
            )
        ):
            current = pressure.Pressure()
        with e.transaction():
            e.db.execute(
                "INSERT OR REPLACE INTO cm_config VALUES(1,?)",
                (settings.model_dump_json(),),
            )
            pressure.publish(e, settings, current)
        self.pressure = current
        self.settings = settings
        if not settings.notify or not settings.enabled:
            self.system_events.clear()
            self.notices.clear()
        if not settings.enabled:
            self.links = {
                k: (p, s, t, "unknown") for k, (p, s, t, _) in self.links.items()
            }
            self.tracks.clear()
        if previous.enabled != settings.enabled:
            self.wake.set()
        e.event.set()


async def monitor(e):
    m = e.codex_memory
    while True:
        m.wake.clear()
        start = time.monotonic()
        try:
            await m.poll(e)
        except Exception:  # noqa: BLE001 - Telemetry must not take down the orchestrator.
            m.error = "sample_unavailable"
        delay = pressure.INTERVAL - (time.monotonic() - start)
        try:
            await asyncio.wait_for(
                m.wake.wait(), delay if delay > 0 else pressure.INTERVAL
            )
        except TimeoutError:
            pass


def allowed(e, project, viewer):
    if project is None:
        return viewer["role"] == "control"
    return (
        project in e.cfg.allowed_projects
        and not e.archived(project)
        and registry.permit(e, project)
    )


def summary(e, m, viewer):
    now = time.time()
    tick = time.monotonic()
    p = m.pressure
    stale = m.settings.enabled and p.stale(tick)
    level = 0 if stale or not m.settings.enabled else p.level
    access = {}

    def permit(pid):
        if pid not in access:
            access[pid] = allowed(e, pid, viewer)
        return access[pid]

    rows = [r for r in m.rows.values() if permit(r["project"])]
    rows.sort(key=lambda r: (r["ended"] is not None, -(r["tree"]["pss"] or 0)))
    totals = [r["tree"]["pss"] for r in rows if r["ended"] is None]
    incomplete = m.tree_incomplete or any(x is None for x in totals)
    partial = (
        incomplete
        or any(r["error"] for r in rows if r["ended"] is None)
        or (m.partial and viewer["role"] == "control")
    )
    limit = pressure.applied(e)
    waiting = 0
    blocked = []
    paused = e.options()["paused"]
    if limit and not paused:
        busy = limit == 2 and pressure.occupied(e)
        classes = {}
        for task, pid in e.db.execute("""
            SELECT id,project FROM jobs WHERE json_extract(body,'$.status')='QUEUED'
            UNION ALL SELECT id,project FROM lab_runs WHERE status IN ('QUEUED','WAITING_FOR_RESOURCES')"""):
            if not permit(pid):
                continue
            if pid not in classes:
                profile = profiles.stored(e, pid)[1]
                classes[pid] = (
                    None
                    if profile.lifecycle_stage in ("PAUSED", "ARCHIVED")
                    else pressure.reason(limit, profile, busy)
                )
            if classes[pid]:
                waiting += 1
                if len(blocked) < 24:
                    blocked.append(
                        {"project": pid, "task": task, "reason": classes[pid]}
                    )
    since = p.since.get("release" if level == 2 else "recover") if level else None
    return {
        "version": 1,
        "at": m.at,
        "stale": stale,
        "error": m.error,
        "system": m.system,
        "rows": rows,
        "total_pss": None if incomplete or m.at is None else sum(totals),
        "partial": partial,
        "settings": m.settings.model_dump(),
        "policy": {
            "level": level,
            "applied": bool(limit),
            "waiting": waiting,
            "blocked": blocked,
            "paused": paused,
            "recover_since": now - (tick - since) if since is not None else None,
        },
    }


def mount(app, e, auth, reload):
    if not hasattr(e, "codex_memory"):
        e.codex_memory = Monitor(e)
    m = e.codex_memory
    readers = asyncio.Semaphore(3)

    @app.get("/api/codex-memory")
    async def snapshot(r: Request):
        viewer = auth.check(r)
        reload()
        return summary(e, m, viewer)

    @app.get("/api/codex-memory/notices")
    async def notices(r: Request):
        viewer = auth.check(r)
        reload()
        if not m.settings.enabled or not m.settings.notify:
            return {"events": []}
        system = [
            {"id": code + str(at), "code": code, "pid": None}
            for code, at in m.system_events.items()
            if at >= time.time() - 90
        ]
        if m.pressure.stale(time.monotonic()) and m.at is not None:
            system = [
                {"id": "stale-" + str(m.pressure.last), "code": "stale", "pid": None}
            ]
        return {
            "events": system
            + [
                {
                    "id": key + "-" + code + "-" + str(at),
                    "code": code,
                    "pid": row["pid"],
                }
                for (key, code), at in m.notices.items()
                if (row := m.rows.get(key))
                and at >= time.time() - 90
                and code in row["alerts"]
                and allowed(e, row["project"], viewer)
            ]
        }

    @app.get("/api/codex-memory/history/{key}")
    async def chart(
        key: str,
        r: Request,
        range: Literal["hour", "day", "week"] = "hour",
        limit: int = Query(default=720, ge=2, le=2048),
    ):
        def scope():
            viewer = auth.check(r)
            reload()
            row = m.rows.get(key)
            if not row or not allowed(e, row["project"], viewer):
                raise HTTPException(404)
            return row

        scope()
        if readers.locked():
            raise HTTPException(429)
        async with readers:
            now = time.time()
            data = await offload(history.series, m.path, m.pin, key, range, now, limit)
            row = scope()
            if data and row["ended"] and row["ended"] >= now - history.RANGES[range][0]:
                data[-1]["ended"] = True
            return {"version": 1, "points": data}

    @app.post("/api/codex-memory/settings")
    async def configure(r: Request, settings: pressure.Settings):
        auth.check(r, True)
        if settings.model_fields_set != set(pressure.Settings.model_fields):
            raise HTTPException(422, "complete settings required")
        m.change(e, settings)
        return m.settings.model_dump()
