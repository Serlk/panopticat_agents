"""Private per-call observations for grounded Strata pairs. No prompts or labels."""

import hmac
import json
from typing import Annotated, Literal

from pydantic import Field

from . import lab_registry as reg
from . import rag_trial
from .policy import Strict, require
from .store import bounded_writer

KIND = "strata_pair"
WINDOW = 100
MODES = ("none", "high")
TOKENS = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens")
Count = Annotated[int, Field(ge=0, le=10**12)]


class Attempt(Strict):
    mode: Literal["none", "high"]
    correction: bool
    ms: float | None = Field(default=None, ge=0, le=86400000, allow_inf_nan=False)
    posts: int | None = Field(default=None, ge=0, le=1)
    reply: bool = False
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_input_tokens: Count | None = None
    reasoning_tokens: Count | None = None


class Ledger(Strict):
    version: Literal[1]
    calls: list[Attempt] = Field(max_length=4)


def stamp(salt, ns, obj, ledger):
    return rag_trial.tag(salt, ns, "strata-cost-v1", [obj["id"], obj["digest"], ledger])


def initialize(salt, ns, item):
    ledger = {"version": 1, "calls": []}
    return item | {"ledger": ledger, "ledger_tag": stamp(salt, ns, item, ledger)}


async def checkpoint(e, ns, salt, active, call, *, elapsed=None, verify=None):
    """Update only a pinned STARTED row. Do not reacquire send authority to record costs."""
    calls = active["ledger"]["calls"].copy()
    slot = {"mode": call.effort, "correction": call.correction}
    if elapsed is None:
        require(
            not any(slot.items() <= row.items() for row in calls),
            "duplicate observation",
        )
        calls.append(slot)
    else:
        require(calls and calls[-1] == slot, "invalid observation")
        calls[-1] = slot | {
            "ms": elapsed,
            "reply": call.reply,
            **{k: call.counters.get(k) for k in (*TOKENS, "posts")},
        }
    ledger = Ledger(version=1, calls=calls).model_dump(exclude_unset=True)
    updated = active | {"ledger": ledger, "ledger_tag": stamp(salt, ns, active, ledger)}
    async with bounded_writer(e, preflight=verify):
        require(
            active["status"] == "STARTED"
            and e.db.execute(
                """UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=1
               AND digest=? AND body=?""",
                (
                    reg.encode(updated).decode(),
                    ns,
                    KIND,
                    active["id"],
                    active["digest"],
                    reg.encode(active).decode(),
                ),
            ).rowcount
            == 1,
            "trial changed",
        )
    return updated


def read(salt, ns, key, digest, body):
    obj = json.loads(body, object_pairs_hook=reg.unique)
    require(
        isinstance(obj, dict)
        and obj["id"] == key
        and obj["digest"] == digest
        and obj["version"] == 1,
        "wrong observation",
    )
    state = obj["status"]
    if state == "HISTORICAL":
        return "historical", []
    require(state in ("RECORDED", "INTERRUPTED", "STARTED"), "unrecognized state")
    if "ledger" not in obj and "ledger_tag" not in obj:
        # Legacy results are not a durable per-attempt record.
        return "legacy", []
    ledger = obj["ledger"]
    require(
        hmac.compare_digest(stamp(salt, ns, obj, ledger), obj["ledger_tag"]),
        "corrupt observation",
    )
    rows = Ledger.model_validate(ledger).calls
    require(
        len({(r.mode, r.correction) for r in rows}) == len(rows),
        "duplicate observation",
    )
    return state.lower(), rows


def summary(rows):
    with_time = [a for a in rows if a.ms is not None]
    posts = [a for a in rows if a.posts == 1]
    fields = {}
    for key in TOKENS:
        readings = [getattr(a, key) for a in posts if getattr(a, key) is not None]
        fields[key] = {
            "observed": sum(readings) if readings else None,
            "reports": len(readings),
        }
    return {
        "attempts": len(rows),
        "corrections": sum(a.correction for a in rows),
        "pending": len(rows) - len(with_time),
        "ms": round(sum(a.ms for a in with_time), 3) if with_time else None,
        "posts": len(posts),
        "unknown_posts": sum(a.posts is None for a in rows),
        "replies": sum(a.reply for a in posts),
        "complete": sum(
            a.input_tokens is not None and a.output_tokens is not None for a in posts
        ),
        **fields,
    }


QUERY = """
SELECT CASE WHEN length(CAST(h.id AS blob))=32 THEN CAST(h.id AS blob) END,
  CASE WHEN length(CAST(h.digest AS blob))=64 THEN CAST(h.digest AS blob) END,
  CASE WHEN length(CAST(o.body AS blob))<=16384 THEN CAST(o.body AS blob) END
FROM lab_history h LEFT JOIN lab_objects o
  ON o.scope=h.scope AND o.kind=h.kind AND o.id=h.id AND o.version=h.version AND o.digest=h.digest
WHERE h.scope=? AND h.kind='strata_pair' AND h.status='STARTED' AND h.version=1
ORDER BY h.seq DESC LIMIT ?
"""


def project(e, ns):
    """Bounded by start sequence, not arbitrary IDs or number of terminal events."""
    salt = e.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    totals = {
        "recorded": 0,
        "interrupted": 0,
        "started": 0,
        "historical": 0,
        "legacy": 0,
        "invalid": 0,
    }
    modes = {mode: [] for mode in MODES}
    seen = set()
    rows = e.db.execute(QUERY, (ns, WINDOW + 1)).fetchall()
    for key, digest, body in rows[:WINDOW]:
        try:
            require(key and digest and body and key not in seen, "missing observation")
            seen.add(key)
            state, entries = read(
                salt,
                ns,
                key.decode("ascii"),
                digest.decode("ascii"),
                body.decode("utf-8"),
            )
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            totals["invalid"] += 1
            continue
        totals[state] += 1
        for item in entries:
            modes[item.mode].append(item)
    return {
        "version": 1,
        "limit": WINDOW,
        "truncated": len(rows) > WINDOW,
        **totals,
        "modes": {mode: summary(items) for mode, items in modes.items()},
    }
