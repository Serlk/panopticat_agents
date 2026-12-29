"""One prospective synthetic replay per sealed MCP proposal and backend.

The HTTP surface can only inspect, declare or withdraw a protocol. The
operator's guarded benchmark records its own result, never an uploaded file.
"""

import asyncio
import json
import secrets
import sqlite3
import time
from typing import Literal

from fastapi import HTTPException, Request

from . import cache_evidence as evidence
from . import lab_registry as reg
from . import memory, rag_reference
from .policy import Strict, require
from .store import bounded_writer

BACKENDS = {"cpu": "CPU TEXT", "npu": "NPU"}
KINDS = {k: "mcp_trial_" + k for k in BACKENDS}
FIELDS = (
    "transport",
    "corpus",
    "revision",
    "index",
    "epoch",
    "normalizer",
    "model",
    "version",
    "space",
)
STEPS = {
    "NONE": {"READY"},
    "READY": {"CANCELLED", "STARTED"},
    "STARTED": {"RECORDED", "INTERRUPTED"},
}
SOURCES = (
    "requirements.lock",
    "config.example.toml",
    "tests/mcp_cache_pilot.sh",
    "tests/mcp_cache_pilot.py",
    "tests/registered_pilot.py",
    "tests/test_system.py",
    "tests/test_file_view.py",
    "tests/test_atlas.py",
    "tests/test_context_delta.py",
    "worker/templates.toml",
    "worker/local_encoder.py",
    "worker/local_order.py",
    "worker/trees.py",
)


class Action(Strict):
    action: Literal["inspect", "register", "cancel"]
    backend: Literal["cpu", "npu"]
    proposal: reg.Digest
    protocol: reg.Digest | None = None
    receipt: reg.Digest | None = None
    confirmed: bool = False


def protocol(backend):
    ref = evidence.pinned("control")
    return {
        "schema": "mcp-serial-v1",
        "backend": BACKENDS[backend],
        "source_digest": reg.service_digest(SOURCES),
        "control": evidence.PINS["control"],
        "identity": {key: ref[key] for key in FIELDS},
        "concurrency": 1,
        "queue": "native",
        "cases": 60,
        "unanswerable": 15,
        "baseline": "cache-disabled",
        "arms": ["empty", "primed"],
        "first": ["cold", "warm", "cold", "warm", "cold"],
        "capacity": 32,
        "ttl_seconds": 120,
        "calls": 980,
        "limits": {
            "memory_bytes": 2_000_000_000,
            "client_bytes": 200_000_000,
            "runtime_seconds": 10800,
        },
        "gate": {
            "parity": "ordered-top5-status-citations",
            "median_gain_percent": 10,
            "p95_growth_percent": 0,
            "min_pairs": 4,
            "min_warm_hits_per_pair": 1,
            "max_busy_per_pair": 0,
        },
        "mode": "SHADOW",
        "review": "INDEPENDENT_REVIEW_REQUIRED",
    }


def binding(e, pid, task, proposal):
    op = rag_reference.RequestData(
        action="inspect", proposal=proposal, reference=evidence.reference()
    )
    ns, sample, sealed, cleaned = rag_reference.scope(e, pid, task, op)
    require(sealed, "unsealed proposal")
    return {
        "scope": ns,
        "project": pid,
        "id": task,
        "sample": sample,
        "proposal": proposal,
    }, cleaned


def rows(e, bound, backend):
    versions = [
        tuple(row)
        for row in e.db.execute(
            """SELECT version,digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=?
           ORDER BY version LIMIT 4""",
            (bound["scope"], KINDS[backend], bound["id"]),
        )
    ]
    audit = e.db.execute(
        """SELECT version,digest,status FROM lab_history
        WHERE scope=? AND kind=? AND id=? ORDER BY seq LIMIT 4""",
        (bound["scope"], KINDS[backend], bound["id"]),
    )
    require(
        [tuple(row) for row in audit]
        == [(v, d, json.loads(body)["status"]) for v, d, body in versions],
        "inconsistent experiment ledger",
    )
    return versions


def recount(report, plan):
    # No arbitrary fields (in particular, prompts and identifiers) in evidence.
    require(
        set(report)
        == set(FIELDS)
        | {
            "schema",
            "concurrency",
            "queue",
            "backend",
            "pairs",
            "capacity_changed",
            "control",
            "short_repeat",
            "qualifying_pairs",
            "independent_review_candidate",
            "status",
            "client_peak_bytes",
            "npu_peak_bytes",
            "peak_bound_bytes",
            "npu_packets",
            "busy",
            "lease_wait_ms",
        },
        "unknown report field",
    )
    for field in ("queue", "backend", "concurrency"):
        require(report[field] == plan[field], "different execution mode")
    checks = [report["control"], report["short_repeat"]]
    for pair in report["pairs"]:
        require(
            set(pair) == {"cold", "warm", "prime", "first", "threshold"},
            "unexpected arm",
        )
        checks.extend(pair[k] for k in ("prime", "cold", "warm"))
    for window in checks:
        require(
            set(window)
            == {
                "n",
                "modes",
                "empty",
                "relevant_at_5",
                "negative_with_hits",
                "stage_ms",
                "full_ms",
                "busy",
                "lease_wait_ms",
                "npu_packets",
            }
            and set(window["stage_ms"]) == set(window["full_ms"]) == {"median", "p95"},
            "unexpected measurement",
        )
    return evidence.audit(report, plan["identity"])


def verify(root, bound, backend, records):
    chain = []
    state = "NONE"
    historical = False
    for i, (version, digest, body) in enumerate(records, 1):
        obj = json.loads(body, object_pairs_hook=reg.unique)
        historical |= obj.pop("historical", False) is True
        require(
            obj.pop("digest") == digest
            and version == obj["version"] == i
            and obj["status"] in STEPS.get(state, ())
            and obj["kind"] == KINDS[backend]
            and all(obj[k] == v for k, v in bound.items())
            and obj["previous"] == (chain[-1]["digest"] if chain else None)
            and obj["plan"] == (chain[0]["digest"] if chain else None)
            and reg.read(root, bound["scope"], digest) == reg.encode(obj),
            "invalid experiment record",
        )
        state = obj["status"]
        if state == "RECORDED":
            require(
                obj["decision"] == recount(obj["aggregate"], chain[0]["protocol"]),
                "result mismatch",
            )
        chain.append(obj | {"digest": digest})
    return chain, historical


def prepare(root, bound, backend, chain, status, **extra):
    require(
        status in STEPS.get(chain[-1]["status"] if chain else "NONE", ()), "spent plan"
    )
    obj = bound | {
        "kind": KINDS[backend],
        "status": status,
        "created": time.time(),
        "previous": chain[-1]["digest"] if chain else None,
        "plan": chain[0]["digest"] if chain else None,
        "version": len(chain) + 1,
        **extra,
    }
    return obj | {"digest": reg.put(root, bound["scope"], reg.encode(obj))}


def append(e, bound, backend, before, obj):
    e.assert_current()
    require(
        e.db.in_transaction and rows(e, bound, backend) == before, "concurrent change"
    )
    reg.register(e, bound["project"], bound["scope"], KINDS[backend], obj)


def public(chain, historical, method, cleaned):
    plan = chain[0] if chain else None
    latest = chain[-1] if chain else None
    original = plan["protocol"] if plan else method
    result = {
        "protocol": reg.sha(reg.encode(original)),
        "settings": original,
        "state": "HISTORICAL" if historical else latest["status"] if latest else "NONE",
        "available": not historical and not cleaned and original == method,
        "receipt": plan["digest"] if plan else None,
        "events": [
            {"status": v["status"], "at": v["created"], "digest": v["digest"]}
            for v in chain
        ],
    }
    if latest and latest["status"] == "RECORDED":
        result.update(decision=latest["decision"], aggregate=latest["aggregate"])
    return result


async def execute(e, pid, task, op, authorize):
    authorize()
    e.assert_current()
    bound, cleaned = binding(e, pid, task, op.proposal)
    before = rows(e, bound, op.backend)
    chain, historical = await memory.bounded_read(
        verify, e.root, bound, op.backend, before
    )
    try:
        method = await memory.bounded_read(protocol, op.backend)
    except (ValueError, OSError):
        if not chain:
            raise
        method = None

    def current():
        authorize()
        e.assert_current()
        require(
            binding(e, pid, task, op.proposal) == (bound, cleaned)
            and rows(e, bound, op.backend) == before,
            "experiment changed",
        )

    current()
    view = public(chain, historical, method, cleaned)
    if op.action == "inspect":
        require(
            not op.confirmed and op.protocol is None and op.receipt is None,
            "unexpected fields",
        )
        return view
    require(
        op.confirmed and not historical and op.protocol == view["protocol"],
        "confirmation required",
    )
    if op.action == "register":
        require(view["available"] and not op.receipt, "not eligible")
        if chain:
            require(view["state"] == "READY", "already consumed")
            return view
        status = "READY"
        meta = {"nonce": secrets.token_hex(16), "protocol": method}
    else:
        require(chain and op.receipt == chain[0]["digest"], "wrong receipt")
        if view["state"] == "CANCELLED":
            return view
        status = "CANCELLED"
        meta = {}
    obj = await memory.bounded_read(
        lambda: prepare(e.root, bound, op.backend, chain, status, **meta)
    )

    async def preflight():
        await memory.bounded_read(
            verify,
            e.root,
            bound,
            op.backend,
            before + [(obj["version"], obj["digest"], reg.encode(obj))],
        )
        if status == "READY":
            require(
                await memory.bounded_read(protocol, op.backend) == method,
                "changed runner",
            )

    async with bounded_writer(e, preflight=preflight):
        current()
        append(e, bound, op.backend, before, obj)
    return public([*chain, obj], False, method, cleaned)


def mount(app, e, auth, config):
    lock = asyncio.Lock()
    pending = 0

    @app.post("/api/advisor/{pid}/{task}/experiment")
    async def operation(pid: str, task: str, r: Request):
        nonlocal pending

        def authorize():
            auth.check(r, True)
            config()

        authorize()
        if pending >= 8:
            raise HTTPException(429, "Busy")
        pending += 1
        try:
            op = Action.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            async with lock:
                return await execute(e, pid, task, op, authorize)
        except (
            ValueError,
            OSError,
            RuntimeError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            OverflowError,
            sqlite3.Error,
        ):
            raise HTTPException(409, "Experiment unavailable") from None
        finally:
            pending -= 1
