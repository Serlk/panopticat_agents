"""Bounded local process history. All counters in KiB, timestamps in seconds."""

import json
import sqlite3
from collections import deque
from contextlib import closing

from .codex_pressure import INTERVAL
from .monitor_history import identity

DAY = 86400
RANGES = {"hour": (3600, 0), "day": (DAY, 0), "week": (7 * DAY, 1)}
MAX_ROWS = 512
SCHEMA = """
CREATE TABLE IF NOT EXISTS cm_admission (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), level INTEGER NOT NULL,
    measured REAL NOT NULL, observed REAL NOT NULL);
CREATE TABLE IF NOT EXISTS cm_config (singleton INTEGER PRIMARY KEY CHECK(singleton=1), body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cm_sessions (id TEXT PRIMARY KEY, at REAL NOT NULL, ended REAL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS cm_recent ON cm_sessions(at);
CREATE TABLE IF NOT EXISTS cm_samples (
    id TEXT NOT NULL, rollup INTEGER NOT NULL, at REAL NOT NULL,
    pss REAL, swap REAL, total REAL, n INTEGER NOT NULL, ns INTEGER NOT NULL, nt INTEGER NOT NULL, gap INTEGER NOT NULL,
    alerts INTEGER NOT NULL, metrics TEXT, PRIMARY KEY(id,rollup,at)
);
CREATE INDEX IF NOT EXISTS cm_retention ON cm_samples(rollup,at);
CREATE TABLE IF NOT EXISTS cm_system(at REAL PRIMARY KEY, body TEXT NOT NULL);
"""
ALERTS = ("high", "critical", "growth", "children")


def trend(points, col):
    """OLS across the most recent contiguous, valid segment only."""
    valid = []
    for p in reversed(points):
        if p[col] is None:
            break
        valid.append(p)
    if len(valid) < 10 or valid[0][0] - valid[-1][0] < 900:
        return None
    center = sum(x[0] for x in valid) / len(valid)
    slope = sum((x[0] - center) * (x[col] - valid[-1][col]) for x in valid)
    return round(slope * 3600 / 1024 / sum((x[0] - center) ** 2 for x in valid), 2)


class Track:
    def __init__(self):
        self.previous_sample = False
        self.points = deque(maxlen=64)
        self.idle_since = self.last_ok = None
        self.above = {}
        self.below = {}
        self.active = {}

    def record(self, row, at, cfg):
        ram, swap = row["client"]["pss"], row["client"]["swap"]
        total = None if ram is None or swap is None else ram + swap
        gap = not self.points or not 0 < at - self.points[-1][0] <= INTERVAL * 1.5
        if gap:
            self.points.clear()
            self.idle_since = None
            self.above.clear()
            self.below.clear()
        if total is not None and not row.get("error"):
            self.last_ok = at
        if row["activity"] != "idle" or total is None:
            self.idle_since = None
            self.active.pop("growth", None)
        elif self.idle_since is None:
            self.idle_since = at
        self.points.append((at, ram, total))
        while self.points[0][0] < at - 1800:
            self.points.popleft()
        growth = trend(self.points, 2)
        idle = self.idle_since is not None and at - self.idle_since >= 1800
        for key, value, threshold in (
            ("high", ram, cfg.warn_mib * 1024),
            ("critical", ram, cfg.critical_mib * 1024),
            ("children", row["children"]["pss"], cfg.warn_mib * 1024),
            ("growth", growth if idle else None, cfg.growth_mib_h),
        ):
            self.above[key] = (
                self.above.get(key, 0) + 1
                if value is not None and value >= threshold
                else 0
            )
            self.below[key] = (
                self.below.get(key, 0) + 1
                if value is not None and value < threshold * 0.9
                else 0
            )
            if self.below[key] >= 3:
                self.active.pop(key, None)
            if self.above[key] >= (1 if key == "growth" else 3):
                self.active.setdefault(key, at)
        visible = [key for key in self.active if key != "growth" or idle]
        if "critical" in visible and "high" in visible:
            visible.remove("high")
        row.update(
            last_ok=self.last_ok,
            trend_ram=trend(self.points, 1),
            trend_total=growth,
            alerts=visible,
            ended=None,
            at=at,
        )
        mask = sum(1 << ALERTS.index(k) for k in visible)
        # Keep process names in the bounded latest summary only.
        metrics = json.dumps(
            [row[k] for k in ("client", "children", "tree")], separators=(",", ":")
        )
        missing = int((gap and self.previous_sample) or total is None)
        self.previous_sample = True
        return (row["id"], at, ram, swap, total, missing, mask, metrics)


def connection(path, pin, mode):
    if identity(path) != pin:
        raise ValueError("state replaced")
    return closing(
        sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=0.2)
    )


def save(path, pin, at, system, rows, records, ended):
    with connection(path, pin, "rw") as db, db:
        db.execute(
            "INSERT OR REPLACE INTO cm_system VALUES(?,?)", (at, json.dumps(system))
        )
        db.executemany(
            "UPDATE cm_sessions SET ended=? WHERE id=? AND ended IS NULL",
            [(at, key) for key in ended],
        )
        db.executemany(
            "INSERT OR REPLACE INTO cm_sessions VALUES(?,?,NULL,?)",
            [(r["id"], at, json.dumps(r, separators=(",", ":"))) for r in rows],
        )
        db.executemany(
            """INSERT INTO cm_samples VALUES(?,0,?,?,?,?,1,1,1,?,?,?)""", records
        )
        # Preserve missing measurements and alert boundaries in the five-minute series.
        db.executemany(
            """INSERT INTO cm_samples VALUES(?,1,?,?,?,?,?,?,?,?,?,NULL)
            ON CONFLICT(id,rollup,at) DO UPDATE SET
            pss=(coalesce(pss,0)*n+coalesce(excluded.pss,0))/(n+excluded.n),
            swap=(coalesce(swap,0)*ns+coalesce(excluded.swap,0))/(ns+excluded.ns),
            total=(coalesce(total,0)*nt+coalesce(excluded.total,0))/(nt+excluded.nt),
            n=n+excluded.n, ns=ns+excluded.ns, nt=nt+excluded.nt,
            gap=gap|excluded.gap, alerts=alerts|excluded.alerts""",
            [
                (
                    key,
                    int(ts // 300) * 300,
                    p,
                    s,
                    t,
                    p is not None,
                    s is not None,
                    t is not None,
                    gap,
                    flags,
                )
                for key, ts, p, s, t, gap, flags, _ in records
            ],
        )
        trim(db, at)


def expire(path, pin, at):
    with connection(path, pin, "rw") as db, db:
        trim(db, at)


def trim(db, at):
    db.execute("DELETE FROM cm_system WHERE at<?", (at - DAY,))
    db.execute(
        "DELETE FROM cm_system WHERE at IN (SELECT at FROM cm_system ORDER BY at DESC LIMIT -1 OFFSET 2881)"
    )
    db.execute("DELETE FROM cm_sessions WHERE at<?", (at - 7 * DAY,))
    db.execute(
        "DELETE FROM cm_sessions WHERE id IN (SELECT id FROM cm_sessions ORDER BY at DESC LIMIT -1 OFFSET ?)",
        (MAX_ROWS,),
    )
    for rollup, age, cap in [(0, DAY, 100000), (1, 7 * DAY, 70000)]:
        # Indexed range trim. A growing installation cannot retain unlimited samples.
        db.execute("DELETE FROM cm_samples WHERE rollup=? AND at<?", (rollup, at - age))
        db.execute(
            """DELETE FROM cm_samples WHERE rowid IN
                (SELECT rowid FROM cm_samples WHERE rollup=? ORDER BY at DESC LIMIT -1 OFFSET ?)""",
            (rollup, cap),
        )


def series(path, pin, key, span, now, limit):
    duration, rollup = RANGES[span]
    with connection(path, pin, "ro") as db:
        data = db.execute(
            """SELECT at,pss,swap,total,gap,alerts FROM cm_samples
            WHERE id=? AND rollup=? AND at BETWEEN ? AND ? ORDER BY at LIMIT 3000""",
            (key, rollup, now - duration, now),
        ).fetchall()
    # Downsample the entire requested period, never just its most recent tail.
    width = max(1, (len(data) + limit - 1) // limit)
    points = []
    prev = None
    for start in range(0, len(data), width):
        part = data[start : start + width]
        flags = 0
        gap = False
        for ts, _, _, _, missing, mask in part:
            gap |= bool(
                missing or (prev is not None and ts - prev > (450 if rollup else 45))
            )
            flags |= mask
            prev = ts
        at, pss, swap, total, _, _ = part[-1]
        points.append(
            {
                "at": at,
                "pss": pss,
                "swap": swap,
                "total": total,
                "gap": gap,
                "ended": False,
                "alerts": [k for i, k in enumerate(ALERTS) if flags & (1 << i)],
            }
        )
    return points
