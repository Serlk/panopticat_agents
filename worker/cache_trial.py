"""Opt-in paired LRU simulation. No vector, prompt, or trace storage."""

import asyncio
import hmac
import json
import secrets
import time
from typing import Literal

from fastapi import HTTPException, Request
from pydantic import Field

from . import atlas, memory, semantic_cache
from . import embedding_profiles as ep
from . import lab_registry as reg
from .policy import Strict, require

PROTOCOL = "panel-cache-v1"
LIMIT = 128
MINIMUM = 20
DURATION = 900
RETAIN = 1800
MAX_TRIALS = 8


class Change(Strict):
    action: Literal["start", "finish", "discard"]
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    generation: reg.Digest
    candidate: Literal["capacity", "ttl"] | None = None
    confirmed: bool


class Arm:
    """Lazy expiration, absolute TTL, read promotion and write-on-success."""

    def __init__(self, capacity, ttl, now):
        self.capacity = capacity
        self.ttl = ttl
        self.last = now
        self.entries = {}
        self.peak = self.hits = self.complete = self.misses = self.evictions = 0
        self.area = 0.0

    def advance(self, now, *, prune=True):
        for key, until in list(self.entries.items()):
            self.area += max(0, min(now, until) - self.last)
            if prune and until <= now:
                del self.entries[key]
        self.last = now

    def lookup(self, keys, now):
        self.advance(now)
        absent = {}
        for key in keys:
            until = self.entries.pop(key, None)
            if until is None:
                absent[key] = None
            else:
                self.entries[key] = until
                self.hits += 1
        self.misses += len(absent)
        self.complete += int(not absent)
        return tuple(absent)

    def fill(self, missing, now):
        # Match semantic_cache.put. Entries expiring during inference still
        # occupy slots until the next lookup, but stop accruing live time.
        self.advance(now, prune=False)
        for key in missing:
            self.entries.pop(key, None)
            if len(self.entries) >= self.capacity:
                self.entries.pop(next(iter(self.entries)))
                self.evictions += 1
            self.entries[key] = now + self.ttl
        self.peak = max(self.peak, len(self.entries))

    def view(self, now):
        extra = sum(
            max(0, min(now, until) - self.last) for until in self.entries.values()
        )
        return {
            "capacity": self.capacity,
            "ttl": self.ttl,
            "hits": self.hits,
            "complete": self.complete,
            "misses": self.misses,
            "evictions": self.evictions,
            "peak": self.peak,
            "entry_seconds": round(self.area + extra, 3),
        }


class Trial:
    def __init__(self, binding, candidate, now):
        self.binding = binding
        self.id = secrets.token_hex(32)
        self.secret = secrets.token_bytes(32)
        self.started = now
        self.ended = None
        self.timer = None
        self.candidate = candidate
        n, ttl = semantic_cache.MAX_ENTRIES, semantic_cache.TTL
        self.base = Arm(n, ttl, now)
        self.other = Arm(
            n // 2 if candidate == "capacity" else n,
            ttl // 2 if candidate == "ttl" else ttl,
            now,
        )
        self.requests = self.rows = self.failed = self.pending = 0
        self.lost = self.gained = self.actual_hits = self.actual_full = 0

    def begin(self, keys, hits, now):
        if (
            self.ended is not None
            or self.requests >= LIMIT
            or now >= self.started + DURATION
        ):
            return None
        # The tuple includes namespace, role-sensitive input digest and profile.
        opaque = [hmac.digest(self.secret, reg.encode(k), "sha256") for k in keys]
        a = self.base.lookup(opaque, now)
        b = self.other.lookup(opaque, now)
        self.requests += 1
        self.pending += 1
        self.rows += len(keys)
        self.actual_hits += hits
        self.actual_full += int(hits == len(keys))
        self.lost += len(set(b).difference(a))
        self.gained += len(set(a).difference(b))
        return a, b

    def settle(self, pending, failed, now):
        if self.ended is not None:
            return
        self.pending -= 1
        if failed:
            self.failed += 1
        else:
            self.base.fill(pending[0], now)
            self.other.fill(pending[1], now)

    def close(self, now):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.ended is not None:
            return
        self.ended = min(self.started + DURATION, now)
        for arm in (self.base, self.other):
            arm.advance(self.ended)
            arm.entries.clear()
        self.secret = None

    def view(self, now):
        now = self.ended if self.ended is not None else now
        a, b = self.base.view(now), self.other.view(now)
        verdict = "RUNNING"
        if self.ended is not None:
            if self.pending or self.failed:
                verdict = "INCOMPLETE"
            elif self.lost:
                verdict = "REGRESSION"
            elif self.requests < MINIMUM:
                verdict = "INSUFFICIENT"
            elif not a["hits"]:
                verdict = "NO_REUSE"
            elif b["peak"] < a["peak"] or b["entry_seconds"] < a["entry_seconds"]:
                verdict = "REVIEW_SAMPLE"
            else:
                verdict = "NO_REDUCTION"
        return {
            "candidate": self.candidate,
            "elapsed": round(now - self.started, 2),
            "requests": self.requests,
            "rows": self.rows,
            "pending": self.pending,
            "failed": self.failed,
            "lost": self.lost,
            "gained": self.gained,
            "actual_hits": self.actual_hits,
            "actual_full": self.actual_full,
            "baseline": a,
            "challenger": b,
            "verdict": verdict,
        }


def binding(e, pid, pin, rev):
    return pid, rev, memory.sha(repr(pin)), ep.SPACE, atlas.epoch(e, pid)


def drop(e, trial):
    pid = trial.binding[0]
    if e.cache_trials.get(pid) is trial:
        e.cache_trials.pop(pid)
        trial.close(time.monotonic())


def finish(e, trial):
    if e.cache_trials.get(trial.binding[0]) is not trial or trial.ended is not None:
        return
    trial.close(time.monotonic())
    trial.timer = asyncio.get_running_loop().call_later(RETAIN, drop, e, trial)


def current(e, key):
    trial = getattr(e, "cache_trials", {}).get(key[0])
    if trial is None:
        return None
    now = time.monotonic()
    if trial.binding != key or (
        trial.ended is not None and now >= trial.ended + RETAIN
    ):
        drop(e, trial)
        return None
    if now >= trial.started + DURATION:
        finish(e, trial)
    return trial


def begin(e, namespace, keys, hits):
    pid, scope, rev, pin, space, _ = namespace
    if scope != "panel" or pid not in getattr(e, "cache_trials", {}):
        return None
    trial = e.cache_trials[pid]
    if trial.binding != (pid, rev, pin, space, atlas.epoch(e, pid)):
        return None
    trial = current(e, trial.binding)
    if trial is None:
        return None
    pending = trial.begin(keys, hits, time.monotonic())
    if pending is not None:
        return trial, pending
    return None


def settle(e, token, failed):
    if token is None:
        return
    trial, pending = token
    pid = trial.binding[0]
    if getattr(e, "cache_trials", {}).get(pid) is not trial or trial.ended is not None:
        return
    if current(e, trial.binding) is not trial or trial.ended is not None:
        return
    try:
        atlas.check_policy(e)
        key = binding(e, pid, memory.scope(e, pid, False)[0], trial.binding[1])
    except atlas.ERRORS:
        drop(e, trial)
        return
    if key != trial.binding:
        drop(e, trial)
        return
    now = time.monotonic()
    if now >= trial.started + DURATION:
        finish(e, trial)
        return
    trial.settle(pending, failed, now)
    if trial.requests == LIMIT and not trial.pending:
        finish(e, trial)


def snapshot(e, pid, pin, rev):
    atlas.check_policy(e)
    return project_view(e, binding(e, pid, pin, rev))


def project_view(e, key):
    trial = current(e, key)
    if not hasattr(e, "cache_trial_key"):
        e.cache_trial_key = secrets.token_bytes(32)
        e.cache_trials = {}
        e.cache_challenges = {}
    if not trial and key not in e.cache_challenges:
        if len(e.cache_challenges) >= 64:
            e.cache_challenges.pop(next(iter(e.cache_challenges)))
        e.cache_challenges[key] = secrets.token_hex(32)
    generation = hmac.digest(
        e.cache_trial_key,
        reg.encode([key, trial.id if trial else e.cache_challenges[key]]),
        "sha256",
    ).hex()
    return {
        "protocol": PROTOCOL,
        "generation": generation,
        "limit": LIMIT,
        "seconds": DURATION,
        "minimum": MINIMUM,
        "retention": RETAIN,
        "baseline_capacity": semantic_cache.MAX_ENTRIES,
        "baseline_ttl": semantic_cache.TTL,
        "trial": trial.view(time.monotonic()) if trial else None,
    }


def change(e, pid, pin, op):
    view = snapshot(e, pid, pin, op.revision)
    require(
        op.confirmed
        and op.generation == view["generation"]
        and (op.action == "start") == (op.candidate is not None),
        "changed experiment",
    )
    if op.action == "start":
        require(
            not view["trial"] and len(e.cache_trials) < MAX_TRIALS and not e.closing,
            "experiment capacity",
        )
        trial = Trial(binding(e, pid, pin, op.revision), op.candidate, time.monotonic())
    else:
        trial = e.cache_trials.get(pid)
        require(trial is not None, "unknown experiment")
        if op.action == "finish":
            require(
                not trial.pending and trial.ended is None, "active input or finished"
            )
    # No await between acceptance of the audit event and publication. A
    # failed write must never start monitoring behind an HTTP error.
    e.emit(
        "CACHE_EXPERIMENT_" + op.action.upper(),
        project=pid,
        source="semantic",
        payload={"protocol": PROTOCOL, "candidate": trial.candidate},
    )
    if op.action == "start":
        e.cache_challenges.pop(trial.binding, None)
        e.cache_trials[pid] = trial
        trial.timer = asyncio.get_running_loop().call_later(DURATION, finish, e, trial)
    elif op.action == "finish":
        finish(e, trial)
    else:
        drop(e, trial)
    return project_view(e, trial.binding)


def close(e):
    for trial in list(getattr(e, "cache_trials", {}).values()):
        drop(e, trial)
    getattr(e, "cache_challenges", {}).clear()


def mount(app, e, auth, config):
    @app.post("/api/semantic/{pid}/cache")
    async def control(pid: str, r: Request):
        auth.check(r, True)
        config()
        try:
            op = Change.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            policy = e.cfg.model_dump()
            pin = memory.scope(e, pid, False)[0]
            await atlas.validate(e, pid, pin, op.revision)
            auth.check(r, True)
            config()
            require(
                policy == e.cfg.model_dump() and memory.scope(e, pid, False)[0] == pin,
                "changed policy",
            )
            return change(e, pid, pin, op)
        except (*atlas.ERRORS, RecursionError):
            raise HTTPException(409, "Unavailable cache experiment") from None
