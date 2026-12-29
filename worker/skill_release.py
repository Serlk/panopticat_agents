"""Owner-controlled, scope-specific overlays. The original SKILL.md is immutable."""

import json
import os
import stat
from dataclasses import dataclass, field, replace

from . import atlas, lab_release, memory, rag_trial, skill_followup
from . import lab_registry as reg
from . import skill_review as review
from .policy import require
from .skill_graph import Entry

KIND = "skill_release"
DRAINED = (
    "APPLIED",
    "REJECTED",
    "FAILED",
    "CANCELLED",
    "COMPLETED",
    "PROPOSAL_ACCEPTED",
)


def slot(agent, category):
    # A comparison changes exactly one description against the physical catalog.
    # Stacking independently scored changes would make the comparison invalid.
    return reg.sha(reg.encode([KIND, agent, category]))


def private_root(e, create=False):
    # Only the approved one-line substitution is kept here. Never export via Lab.
    directory = e.root / "skill-versions"
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    s = directory.lstat()
    require(
        directory.resolve(strict=True) == directory
        and stat.S_ISDIR(s.st_mode)
        and s.st_uid == os.getuid()
        and not s.st_mode & 0o077,
        "unsafe release storage",
    )
    return directory


def latest(e, ns, agent, category):
    key = slot(agent, category)
    r = e.db.execute(
        "SELECT version,digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=? ORDER BY version DESC LIMIT 1",
        (ns, KIND, key),
    ).fetchone()
    if not r:
        return None
    version, digest, body = r
    obj = json.loads(body, object_pairs_hook=reg.unique)
    require(
        obj["id"] == key
        and obj["version"] == version
        and obj["digest"] == digest
        and (obj["agent"], obj["category"]) == (agent, category),
        "invalid version",
    )
    if obj["status"] == "HISTORICAL":
        return obj
    audit = [
        tuple(item)
        for item in e.db.execute(
            "SELECT status,digest FROM lab_history WHERE scope=? AND kind=? AND id=? AND version=? ORDER BY seq LIMIT 3",
            (ns, KIND, key, version),
        )
    ]
    expected = [("ACTIVE", digest)]
    if obj["status"] == "ROLLED_BACK":
        expected.append(("ROLLED_BACK", digest))
    require(
        audit == expected and obj["status"] == expected[-1][0], "invalid release audit"
    )
    return obj


def check_review(e, pid, receipt, desc, method, revision):
    evidence = skill_followup.evidence(e, pid, receipt)
    m, plan = evidence.match, evidence.plan
    review.eligibility(m, method, plan, evidence.metrics)
    require(m.revision == revision, "different revision")
    decision = review.state(e, m)
    require(decision and decision["status"] == "ENDORSED", "endorsement required")
    key = lab_release.review_key(review.PUBLIC, m.ns)
    signed = review.checked(e, m, decision, plan, key)
    fields, content = review.packet(e, pid, evidence, desc)
    raw = reg.encode(
        fields | {"nonce": signed["nonce"], "reviewer": signed["reviewer"]}
    )
    require(reg.sha(raw) == signed["packet_sha256"], "different reviewed packet")
    return m, (evidence.entry, content), signed, plan["k"]


def manifest(m, version, signed, address):
    return {
        "id": slot(m.agent, m.category),
        "version": version,
        "scope": m.ns,
        "agent": m.agent,
        "category": m.category,
        "policy": signed["policy"],
        "receipt": m.receipt,
        "packet": signed["packet_sha256"],
        "address": address,
    }


def activate(e, pid, raw, confirmation):
    require(
        len(raw) <= review.LIMIT and confirmation == reg.sha(raw),
        "confirm exact packet",
    )
    data = json.loads(raw, object_pairs_hook=reg.unique)
    require(data["project"] == pid, "different project")
    e.assert_current()
    method = rag_trial.methodology()
    git = memory.scope(e, pid, False)[2]
    m, _, signed, _ = check_review(
        e, pid, data["receipt"], data["after"], method, memory.head(git)
    )
    require(signed["packet_sha256"] == confirmation, "packet changed")
    payload = reg.encode([signed["nonce"], data["after"]])
    address = reg.put(private_root(e, True), m.ns, payload)
    with e.transaction():
        e.assert_current()
        current = latest(e, m.ns, m.agent, m.category)
        if current and current["status"] == "ACTIVE":
            require(
                current["packet"] == confirmation, "roll back the current version first"
            )
            verify_record(e, m.ns, current)
            return current
        require(
            not e.db.execute(
                "SELECT 1 FROM lab_objects WHERE scope=? AND kind=? AND id=? AND json_extract(body,'$.receipt')=? LIMIT 1",
                (m.ns, KIND, slot(m.agent, m.category), m.receipt),
            ).fetchone(),
            "fresh trial required",
        )
        version = current["version"] + 1 if current else 1
        doc = manifest(m, version, signed, address)
        obj = doc | {
            "status": "ACTIVE",
            "digest": reg.put(e.root, m.ns, reg.encode(doc)),
        }
        reg.register(e, pid, m.ns, KIND, obj)
        require(reg.read(private_root(e), m.ns, address) == payload, "version changed")
        again, _, current_signed, _ = check_review(
            e, pid, m.receipt, data["after"], method, memory.head(git)
        )
        require(again == m and current_signed == signed, "review changed")
        e.assert_current()
        return obj


def verify_record(e, ns, obj):
    data = {k: v for k, v in obj.items() if k not in ("status", "digest")}
    require(reg.read(e.root, ns, obj["digest"]) == reg.encode(data), "invalid release")


def rollback(e, pid, agent, category, confirmation):
    # Withdrawal must work after revocation, key rotation or loss of the sidecar.
    e.project(pid)
    ns = reg.scope(e, pid)
    with e.transaction():
        e.assert_current()
        obj = latest(e, ns, agent, category)
        require(
            obj
            and obj["digest"] == confirmation
            and obj["status"] in ("ACTIVE", "ROLLED_BACK"),
            "unexpected release",
        )
        if obj["status"] == "ROLLED_BACK":
            return obj
        # A submission uses the same writer and rechecks pins before committing.
        busy = e.db.execute(
            """
            SELECT 1 FROM jobs WHERE project=?
              AND json_extract(body,'$.status') NOT IN (SELECT value FROM json_each(?))
              AND json_extract(body,?)=? LIMIT 1
        """,
            (
                pid,
                json.dumps(DRAINED),
                "$.profile.skill_versions." + agent,
                confirmation,
            ),
        ).fetchone()
        require(not busy, "drain tasks using this version first")
        updated = obj | {"status": "ROLLED_BACK"}
        require(
            e.db.execute(
                "UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=? AND body=?",
                (
                    reg.encode(updated).decode(),
                    ns,
                    KIND,
                    obj["id"],
                    obj["version"],
                    reg.encode(obj).decode(),
                ),
            ).rowcount
            == 1,
            "version changed",
        )
        reg.event(e, pid, ns, KIND, updated)
        e.assert_current()
        return updated


@dataclass(frozen=True)
class Release:
    name: str
    entry: Entry = field(repr=False)
    content: bytes = field(repr=False)
    digest: str
    version: int
    k: int

    def apply(self, index):
        return replace(index, entries=index.entries | {self.name: self.entry})


def resolve(e, p, category, agent, index, *, revision=None, method=None, pin=None):
    """No changes to other scopes. Invalid new suggestions fall back to the base.
    An already bound task, however, may never silently switch content.
    """
    try:
        pid = p.project_id
        ns = reg.scope(e, pid)
        obj = latest(e, ns, agent, category)
        if not obj or obj["status"] != "ACTIVE":
            require(pin is None, "inactive version")
            return None
        e.assert_current()
        require(pin is None or pin == obj["digest"], "version retired")
        verify_record(e, ns, obj)
        nonce, desc = json.loads(reg.read(private_root(e), ns, obj["address"]))
        if revision is None:
            revision = memory.head(memory.scope(e, pid, False)[2])
        m, (old, content), signed, k = check_review(
            e, pid, obj["receipt"], desc, method or rag_trial.methodology(), revision
        )
        require(
            m.ns == ns
            and (m.agent, m.category) == (agent, category)
            and signed["nonce"] == nonce
            and manifest(m, obj["version"], signed, obj["address"])
            | {"status": "ACTIVE", "digest": obj["digest"]}
            == obj,
            "mismatched release",
        )
        require(index.entries[m.name] == old, "different skill")
        entry = replace(
            old, description=desc, size=len(content), digest=reg.sha(content)
        )
        require(latest(e, ns, agent, category) == obj, "stale version")
        return Release(m.name, entry, content, obj["digest"], obj["version"], k)
    except atlas.ERRORS + (RecursionError,):
        if pin is not None:
            raise ValueError("pinned skill version unavailable") from None
        return None


async def preflight(e, pid, agent, category):
    # Recompute the code fingerprint outside the event loop, and only for
    # actually activated scopes. The synchronous resolver still checks state.
    try:
        current = latest(e, reg.scope(e, pid), agent, category)
        if current and current["status"] == "ACTIVE":
            return await memory.bounded_read(rag_trial.methodology)
    except atlas.ERRORS + (RecursionError,):
        pass
    return None


def check_pins(e, pid, profile):
    for agent, pin in profile.get("skill_versions", {}).items():
        obj = latest(e, reg.scope(e, pid), agent, profile["category"])
        require(
            obj and obj["status"] == "ACTIVE" and obj["digest"] == pin,
            "skill version changed",
        )


def status(e, pid, agent, category, *, method=None):
    obj = latest(e, reg.scope(e, pid), agent, category)
    if not obj:
        return {"status": "ORIGINAL"}
    result = {k: obj[k] for k in ("status", "version", "digest", "receipt")}
    if obj["status"] == "ACTIVE":
        from . import context

        p = memory.scope(e, pid, False)[1]
        if not resolve(e, p, category, agent, context.catalog(e, p), method=method):
            result["status"] = "UNVERIFIED"
    return result


async def observation(e, pid, match):
    """Only show a version belonging to the comparison being viewed."""
    try:
        current = latest(e, match.ns, match.agent, match.category)
        if current and current["receipt"] == match.receipt:
            method = await preflight(e, pid, match.agent, match.category)
            result = status(e, pid, match.agent, match.category, method=method)
            require(result.get("digest") == current["digest"], "version changed")
            return {"status": result["status"], "version": result["version"]}
    except atlas.ERRORS + (RecursionError,):
        return {"status": "UNVERIFIED"}
    return None
