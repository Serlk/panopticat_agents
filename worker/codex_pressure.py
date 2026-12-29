"""Codex telemetry preferences and a passive-by-default scheduler gate."""

import time

from pydantic import Field, model_validator

from .policy import Strict

INTERVAL = 30


class Settings(Strict):
    enabled: bool = True
    notify: bool = True
    guard: bool = False
    warn_mib: int = Field(default=2048, ge=1, le=2**24)
    critical_mib: int = Field(default=4096, ge=2, le=2**24)
    growth_mib_h: int = Field(default=256, ge=1, le=2**24)
    low_mib: int = Field(default=5120, ge=1, le=2**24)
    severe_mib: int = Field(default=3072, ge=1, le=2**24)
    release_mib: int = Field(default=4096, ge=1, le=2**24)
    recover_mib: int = Field(default=6144, ge=1, le=2**24)
    enter_s: int = Field(default=60, ge=30, le=3600)
    exit_s: int = Field(default=120, ge=30, le=3600)

    @model_validator(mode="after")
    def ordered(self):
        if not (
            self.severe_mib < self.release_mib < self.low_mib < self.recover_mib
            and self.warn_mib < self.critical_mib
        ):
            raise ValueError("invalid threshold ordering")
        return self


class Pressure:
    """Independent dwell timers. No sleep, dispatch, or mutation of jobs."""

    def __init__(self):
        self.last = None
        self.level = 0
        self.since = {}

    def stale(self, now):
        return self.last is None or not 0 <= now - self.last <= 2 * INTERVAL

    def observe(self, available, now, settings):
        if available is None:
            self.since.clear()
            return
        if self.stale(now):
            self.level = 0
        if self.last is None or now - self.last > INTERVAL * 1.5 or now < self.last:
            self.since.clear()
        self.last = now
        for key, holds in (
            ("low", available < settings.low_mib * 1024),
            ("severe", available < settings.severe_mib * 1024),
            ("release", available >= settings.release_mib * 1024),
            ("recover", available >= settings.recover_mib * 1024),
        ):
            if holds:
                self.since.setdefault(key, now)
            else:
                self.since.pop(key, None)

        def held(key, seconds):
            return key in self.since and now - self.since[key] >= seconds

        if held("severe", settings.enter_s):
            self.level = 2
        elif held("recover", settings.exit_s):
            self.level = 0
        elif (
            self.level == 2
            and held("release", settings.exit_s)
            or self.level == 0
            and held("low", settings.enter_s)
        ):
            self.level = 1


def applied(e):
    monitor = getattr(e, "codex_memory", None)
    if (
        monitor
        and monitor.settings.enabled
        and monitor.settings.guard
        and not monitor.pressure.stale(time.monotonic())
    ):
        return monitor.pressure.level
    return 0


def occupied(e):
    return bool(
        getattr(e, "reserved", None)
        or e.db.execute("""
        SELECT 1 FROM lab_workloads WHERE device != 'HOST'
        UNION ALL SELECT 1 FROM lab_leases
        UNION ALL SELECT 1 FROM units LIMIT 1
    """).fetchone()
    )


def reason(level, profile, busy):
    if not level:
        return None
    if getattr(profile, "ram_class", None) == "high":
        return "heavy"
    # All worker jobs consuming an Engine slot are compute launches. An
    # unknown estimate only participates in the severe concurrency limit.
    return "one_at_a_time" if level == 2 and busy else None


def clear_external(e):
    if e.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cm_admission'"
    ).fetchone():
        e.db.execute("DELETE FROM cm_admission")


def publish(e, settings, pressure):
    # The owner CLI runs outside the event loop. Share no process identifiers,
    # samples or task data. Never renew a stale reading on a poll failure.
    if (
        not settings.enabled
        or not settings.guard
        or not pressure.level
        or pressure.last is None
    ):
        clear_external(e)
        return
    now = time.monotonic()
    if pressure.stale(now):
        clear_external(e)
        return
    e.db.execute(
        "INSERT OR REPLACE INTO cm_admission VALUES(1,?,?,?)",
        (pressure.level, pressure.last, time.time() - (now - pressure.last)),
    )


def external_reason(e, pid):
    """Read the monitor's decision in the CLI admission transaction."""
    from . import profiles

    if not e.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cm_admission'"
    ).fetchone():
        return None
    row = e.db.execute(
        "SELECT level,measured,observed FROM cm_admission WHERE singleton=1"
    ).fetchone()
    if not row:
        return None
    level, tick, wall = row
    if (
        level not in (1, 2)
        or not 0 <= time.monotonic() - tick <= 2 * INTERVAL
        or not 0 <= time.time() - wall <= 2 * INTERVAL
    ):
        return None
    return reason(level, profiles.stored(e, pid)[1], level == 2 and occupied(e))
