"""Short-lived receipts for exact references already delivered to one chat."""

import hashlib
import json
import secrets
import time
from collections import OrderedDict
from typing import Literal, TypedDict

from pydantic import Field

from .policy import Strict, require

TTL_SECONDS = 120
MAX_RECEIPTS = 128
MAX_REFERENCES = 80
BUDGETS = {"compact": 900, "standard": 2400, "expanded": 6400}


class ContextOptions(Strict):
    chat_ref: str = Field(pattern=r"^chat-[a-f0-9]{12}$")
    level: Literal["compact", "standard", "expanded"] = "compact"
    previous_receipt: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    include_dependencies: bool = False
    brief: bool = False


class Receipt(TypedDict):
    scope: bytes
    references: tuple[bytes, ...]
    expires: float


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).digest()


def chat_scope(e, project, options):
    from . import board

    turn = board.lookup(e, "turn-" + options.chat_ref[5:])
    require(
        turn
        and turn["project"] == project
        and turn["source"] == "codex"
        and turn["status"] == "RUNNING"
        and turn.get("session"),
        "active chat reference required",
    )
    active = e.db.execute(
        "SELECT project FROM active_sessions WHERE sid=?", (turn["session"],)
    ).fetchone()
    require(active and active[0] == project, "different chat project")
    return digest([project, turn["session"], options.chat_ref])


def deliver(e, options, binding, matches):
    """Suppress only exact projections found again under a matching receipt."""
    if not hasattr(e, "context_receipts"):
        e.context_receipts = OrderedDict()
    cache: OrderedDict[str, Receipt] = e.context_receipts
    now = time.monotonic()
    for key in [key for key, entry in cache.items() if entry["expires"] <= now]:
        del cache[key]

    scope = digest([binding[0].hex(), *binding[1:]])
    previous = cache.get(options.previous_receipt)
    same_scope = previous is not None and previous["scope"] == scope
    known = previous["references"] if same_scope else ()
    fingerprints = [digest(match) for match in matches]
    added = [
        match
        for match, fingerprint in zip(matches, fingerprints, strict=True)
        if fingerprint not in known
    ]

    # Retain exact matches across A -> B -> A in this receipt chain only.
    # Current references move to the end. Eviction causes a resend, never omission.
    history = dict.fromkeys(known)
    for fingerprint in fingerprints:
        history.pop(fingerprint, None)
        history[fingerprint] = None
    receipt = secrets.token_hex(16)
    cache[receipt] = {
        "scope": scope,
        "references": tuple(history)[-MAX_REFERENCES:],
        "expires": previous["expires"] if same_scope else now + TTL_SECONDS,
    }
    while len(cache) > MAX_RECEIPTS:
        cache.popitem(last=False)
    return added, receipt, same_scope


def compact(result):
    """Omit diagnostic counters, never a reference, provenance, or a reset warning."""
    context = result["context"]
    coverage = context["coverage"]
    brief = {"receipt": context["receipt"]}
    if context["receipt_status"] == "reset":
        brief["reset"] = True
    if n := coverage["reused_references"]:
        brief["reused"] = n
    if coverage["weak_overlap"]:
        brief["weak_overlap"] = True
    return result | {"context": brief}
