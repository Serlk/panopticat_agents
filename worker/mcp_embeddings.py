"""Private, volatile measurements for the existing Atlas embedding cache."""

import hmac
import os
import secrets
from collections import OrderedDict, deque

from . import atlas, embedding_profiles

PROJECTS = 32
REMEMBER = 256
SAMPLES = 512
HORIZON = 600
BOUNDS = (10, 30, 120, HORIZON)


def key(e, pid, owner, client, pin, rev, generation, inputs, policy):
    if not hasattr(e, "mcp_nonce"):
        e.mcp_nonce = secrets.token_bytes(32)
    # Exact bytes as prepared for the encoder; changing case or whitespace in
    # source code is not safe. In particular never pool two model spaces.
    identity = (
        "atlas-input-v1",
        os.getuid(),
        pid,
        owner,
        client,
        pin,
        rev,
        generation,
        atlas.VERSION,
        embedding_profiles.SPACE,
        embedding_profiles.REVISION,
        policy,
        inputs,
    )
    return hmac.digest(e.mcp_nonce, repr(identity).encode(), "sha256")


def observe(e, pid, policy, stamp, now, hit):
    """Intervals between cache probes, including attempts that later fail."""
    if not hasattr(e, "mcp_windows"):
        e.mcp_windows = OrderedDict()
    windows = e.mcp_windows
    window = windows.pop(pid, None)
    if window is None or window[0] != policy:
        window = (policy, OrderedDict(), deque(maxlen=SAMPLES))
    if len(windows) >= PROJECTS:
        windows.popitem(last=False)
    windows[pid] = window
    _, recent, counts = window
    while recent and now - next(iter(recent.values())) > HORIZON:
        recent.popitem(last=False)
    last = recent.pop(stamp, None)
    if len(recent) >= REMEMBER:
        recent.popitem(last=False)
    recent[stamp] = now
    bucket = (
        None
        if last is None
        else next((i for i, n in enumerate(BOUNDS) if 0 <= now - last <= n), None)
    )
    counts.append((bucket, hit))


def report(e, records):
    allowed = {
        r["id"]
        for r in records
        if r["allowed"]
        and not r["archived"]
        and "codex" in r["providers"]
        and r["stage"] not in ("ARCHIVED", "PAUSED")
    }
    policy = e.cfg.mcp_embedding_policy
    result = []
    for pid, (mode, _, counts) in getattr(e, "mcp_windows", {}).items():
        if mode != policy or pid not in allowed:
            continue
        result.append(
            {
                "project": pid,
                "probes": len(counts),
                "hits": sum(hit for _, hit in counts),
                "intervals": [
                    sum(b == i for b, _ in counts) for i in range(len(BOUNDS))
                ],
                "misses_120": sum(
                    b is not None and b <= 2 and not hit for b, hit in counts
                ),
            }
        )
    return {
        "policy": policy,
        "limit": SAMPLES,
        "remember": REMEMBER,
        "projects": result,
    }
