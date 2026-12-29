"""Owner-controlled local CPU training admission. Never changes host power or GPU mode."""

import argparse
import json
import sys
import time

import psutil

from .policy import require

MODES = {
    "DEVELOPMENT",
    "GAMING",
    "AI_INFERENCE",
    "AI_TRAINING",
    "RENDERING",
    "BATTERY_SAVER",
    "IDLE",
}


def profile(e):
    row = e.db.execute(
        "SELECT profile,draining FROM lab_node_policy WHERE node='local-cpu'"
    ).fetchone()
    return (row[0], bool(row[1])) if row else ("DEVELOPMENT", False)


def blocked(e, *, benchmark_owner=None):
    mode, draining = profile(e)
    if draining:
        return "draining"
    if mode not in {"DEVELOPMENT", "AI_TRAINING", "IDLE"}:
        return "reserved"
    from .lab_workloads import occupied

    if benchmark_owner is not None:
        # Keep the exact CPU reservation while rechecking all other admissions.
        if e.db.execute(
            "SELECT 1 FROM lab_workloads WHERE NOT (device='CPU' AND kind='BENCHMARK' AND lane='slot-0' AND owner=?) LIMIT 1",
            (benchmark_owner,),
        ).fetchone():
            return "reserved"
    elif occupied(e) or occupied(e, "NPU"):
        return "reserved"
    if psutil.virtual_memory().available < 1024**3:
        return "low_ram"
    return ""


def configure(e, mode, drain):
    require(mode in MODES and type(drain) is bool, "unknown profile")
    with e.transaction():
        e.db.execute(
            "INSERT OR REPLACE INTO lab_node_policy VALUES('local-cpu',?,?,?)",
            (mode, int(drain), time.time()),
        )
        e.emit(
            "LAB_CAPACITY",
            source="lab",
            agent="local-cpu",
            payload={"mode": mode, "draining": drain},
        )


def main():
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=sorted(MODES))
    parser.add_argument("--admission", choices=["drain", "resume"])
    from . import lab_workloads

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reserve", choices=sorted(lab_workloads.HOLD))
    group.add_argument("--release")
    args = parser.parse_args()
    e = Store(load())
    with e.lock("capacity-policy"):
        administer(e, args, parser)


def administer(e, args, parser):
    from . import lab_workloads

    if args.reserve or args.release is not None:
        if not sys.stdin.isatty() or args.mode or args.admission:
            parser.error("terminal and one capacity action required")
        if args.reserve:
            lab_workloads.reserve(e, args.reserve)
        else:
            lab_workloads.unreserve(e, args.release)
    if args.mode or args.admission:
        if not sys.stdin.isatty() or not (args.mode and args.admission):
            parser.error("terminal, mode and admission required")
        configure(e, args.mode, args.admission == "drain")
    mode, drain = profile(e)
    reservation = e.db.execute(
        "SELECT token FROM lab_workloads WHERE lane='external'"
    ).fetchone()
    print(
        json.dumps(
            {
                "node": "local-cpu",
                "mode": mode,
                "draining": drain,
                "training_blocked_by": blocked(e),
                "reservation_id": reservation[0] if reservation else None,
                "workloads": lab_workloads.projection(e, None)[1],
            }
        )
    )


if __name__ == "__main__":
    main()
