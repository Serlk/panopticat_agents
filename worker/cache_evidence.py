"""Recompute the paired MCP replay decision from one aggregate. No device or service."""

import hashlib
import json
import math
import os
import stat
from decimal import Decimal
from functools import cache
from pathlib import Path


def require(condition):
    if not condition:
        raise ValueError("invalid or incomplete cache evidence")


def count(n):
    require(type(n) is int and n >= 0)
    return n


def timing(ms):
    require(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0)
    return ms


def lease_wait(row):
    busy = count(row["busy"])
    elapsed = Decimal(str(timing(row["lease_wait_ms"])))
    # Replay.scheduled sleeps at least 750 ms for each recoverable refusal.
    require(elapsed >= 750 * busy if busy else elapsed == 0)
    return elapsed


def window(row, n, modes, width):
    require(count(row["n"]) == n and row["modes"].keys() <= modes)
    require(sum(count(v) for v in row["modes"].values()) == n)
    require(count(row["negative_with_hits"]) == 0)
    require(count(row["empty"]) == (15 if n == 60 else 2))
    require(count(row["relevant_at_5"]) == n - row["empty"])
    for k in ("median", "p95"):
        require(timing(row["stage_ms"][k]) <= timing(row["full_ms"][k]))
    for k in ("stage_ms", "full_ms"):
        require(row[k]["median"] <= row[k]["p95"])
    packets = count(row["npu_packets"])
    used = row["modes"].get("NPU", 0)
    require((used + width - 1) // width <= packets <= used)
    return count(row["busy"]), packets, lease_wait(row)


def audit(report, reference):
    # Compare identities to a separately pinned corpus, never to the supplied
    # aggregate itself. A reviewed new corpus needs a new reference.
    for field in (
        "corpus",
        "revision",
        "model",
        "version",
        "index",
        "epoch",
        "space",
        "normalizer",
        "transport",
    ):
        require(
            type(report[field]) is type(reference[field])
            and report[field] == reference[field]
        )
    require(
        count(report["schema"]) == 1
        and report["status"] == "verified"
        and "reason" not in report
    )
    require(report["capacity_changed"] is False and len(report["pairs"]) == 5)
    width = count(report["concurrency"])
    require((width, report["queue"]) in ((1, "native"), (10, "synthetic grouped")))
    require(report["backend"] in {"CPU TEXT", "NPU"})
    device = report["backend"] == "NPU"
    client = count(report["client_peak_bytes"])
    peak = count(report["npu_peak_bytes"]) if device else 0
    require(device or report["npu_peak_bytes"] is None)
    require(0 < client <= 200_000_000 and 0 <= peak <= 1_800_000_000)
    require(
        (not device or peak > 0) and client + peak == count(report["peak_bound_bytes"])
    )
    base = {"NPU"} if device else {"TEXT"}
    checks = [
        window(report["control"], 60, base, width),
        window(report["short_repeat"], 10, {"CACHE"} if device else base, width),
    ]
    qualifying = time_only = hits = 0
    for i, pair in enumerate(report["pairs"]):
        require(pair["first"] == ("cold", "warm")[i % 2])
        for mode in ("prime", "cold", "warm"):
            checks.append(
                window(
                    pair[mode],
                    60,
                    base | ({"CACHE"} if device and mode == "warm" else set()),
                    width,
                )
            )
        cold, warm = pair["cold"], pair["warm"]
        c, w = cold["full_ms"], warm["full_ms"]
        # Use decimal arithmetic on the reported ms so the 10% boundary is exact.
        faster = (
            c["median"] > 0
            and Decimal(str(w["median"])) * 10 <= Decimal(str(c["median"])) * 9
            and w["p95"] <= c["p95"]
        )
        time_only += int(faster)
        cached = warm["modes"].get("CACHE", 0)
        hits += cached
        qualified = faster and cached > 0 and cold["busy"] == warm["busy"] == 0
        require(pair["threshold"] is qualified)
        qualifying += int(qualified)
    # Indexing and the initial ten-item probe also consume device leases.
    require(count(report["busy"]) >= sum(r[0] for r in checks))
    require(count(report["npu_packets"]) >= sum(r[1] for r in checks))
    # Each window and the total are independently rounded to 0.01 ms.
    tolerance = Decimal("0.005") * (1 + sum(busy > 0 for busy, _, _ in checks))
    unobserved = lease_wait(report) - sum(r[2] for r in checks)
    other_busy = report["busy"] - sum(r[0] for r in checks)
    require(unobserved + tolerance >= 750 * other_busy)
    require(other_busy or unobserved <= tolerance)
    require(device or report["busy"] == report["npu_packets"] == 0)
    require(count(report["qualifying_pairs"]) == qualifying)
    candidate = width == 1 and qualifying >= 4
    require(report["independent_review_candidate"] is candidate)
    return {
        "timing_pairs": time_only,
        "qualified_pairs": qualifying,
        "warm_hits": hits,
        "warm_requests": 300,
        "decision": "INDEPENDENT_REVIEW_REQUIRED" if candidate else "KEEP_CAPACITY",
    }


def unique(items):
    result = dict(items)
    require(len(result) == len(items))
    return result


# Only the reviewed, packaged synthetic reports. No operator paths, model text,
# user history or project files participate in this global reference.
EXAMPLES = Path(__file__).resolve().parents[1] / "docs/examples"
PINS = {
    "control": "4dc4c98b3765d086c88bdcbe06de3beab98c7a24054d7c4d7ec324af5a82348f",
    "checked-npu": "857fb6bcc3e8156d9bbd430f96f1550a64385eb0f105636d6cd55dea056ede98",
    "checked-cpu": "83de37a2d0a708909f5fa6f71e2cd6bca165334c08a02ce5d9b370704c153e9d",
}


def pinned(name):
    expected = PINS[name]
    path = EXAMPLES / f"mcp-cache-{name}.json"
    require(path.resolve(strict=True) == path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        require(stat.S_ISREG(os.fstat(fd).st_mode))
        raw = f.read(65537)
    require(len(raw) <= 65536 and hashlib.sha256(raw).hexdigest() == expected)
    return json.loads(raw, object_pairs_hook=unique)


def reference():
    return hashlib.sha256(
        json.dumps(["mcp-cache-reference-v1", PINS], sort_keys=True).encode()
    ).hexdigest()


def recount():
    """Always re-read the fixed bytes for explicit operator actions."""
    try:
        ref = pinned("control")
        results = []
        for name in ("checked-npu", "checked-cpu"):
            report = pinned(name)
            counts = audit(report, ref)
            require(
                report["concurrency"] == 10 and counts["decision"] == "KEEP_CAPACITY"
            )
            results.append(
                {
                    **counts,
                    "backend": report["backend"],
                    "peak_bound_bytes": report["peak_bound_bytes"],
                    "short_hits": report["short_repeat"]["modes"].get("CACHE", 0),
                    "sha256": PINS[name],
                }
            )
        return {
            "reference": reference(),
            "corpus": ref["corpus"],
            "revision": ref["revision"],
            "version": ref["version"],
            "model": ref["model"],
            "runs": results,
        }
    except (
        OSError,
        RuntimeError,
        TypeError,
        KeyError,
        ValueError,
        AttributeError,
        OverflowError,
    ):
        return None


@cache
def published():
    """The ordinary dashboard need not read the reports on every refresh."""
    return recount()
