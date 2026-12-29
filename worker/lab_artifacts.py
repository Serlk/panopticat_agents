"""Private Lab history and offline garbage collection of unreferenced blobs only."""

import argparse
import json
import re
import sys
import time

from . import history_window as ledger
from . import lab_registry as reg
from .policy import require

GRACE = 30 * 86400


def history_binding(e, pid):
    from . import atlas, rag_reports

    ns = reg.scope(e, pid)
    stamp = None
    # Resolve before the first report exists, too. A new report above the
    # cursor's high-water mark cannot change an otherwise identical scope.
    try:
        stamp = rag_reports.binding(e, pid)[1]
    except atlas.ERRORS:
        pass
    return ns, stamp


def history_window(e, binding, before, seq_limit, limit, *, high=ledger.MAX_KEY):
    """Include invisible positions in the scan budget, without exposing metadata."""
    from . import rag_reports

    ns, stamp = binding
    for seq, at, kind, key, status, version, digest, allowed in ledger.rows(
        e.db,
        ledger.LAB,
        """seq,at,kind,id,status,version,digest,kind NOT IN (?,'atlas_trial','skill_trial','skill_report','skill_review','skill_release') OR EXISTS (
                SELECT 1 FROM lab_objects AS o
                WHERE o.scope=h.scope AND o.kind=h.kind AND o.id=h.id AND o.version=h.version
                AND o.digest=h.digest AND json_extract(o.body,'$.policy')=?
            )""",
        (rag_reports.KIND, stamp),
        ns,
        before,
        seq_limit,
        limit,
        high,
    ):
        item = (
            {
                "id": -seq,
                "source": "lab",
                "at": at,
                "event": f"LAB_{kind.upper()}_{status}",
                "artifact_id": key,
                "version": version,
                "digest": digest,
            }
            if allowed
            else None
        )
        yield at, seq, item


def timeline(e, pid, before, limit):
    return [
        item
        for _, _, item in history_window(
            e, history_binding(e, pid), before, ledger.PAST_END, limit
        )
        if item
    ]


def verify_orphan(e, ns, digest):
    from .lab_lora_data import copy_base

    path = reg.path_for(e.root, ns, digest)
    if path.lstat().st_size > reg.BOUND:
        copy_base(path, digest)
    else:
        reg.read(e.root, ns, digest)


def collect(e, pid, expected=None):
    """Inactive service only. Protect all revisions and current checkpoint of each job."""
    with e.lock("orchestrator"), e.transaction():
        ns = reg.scope(e, pid)
        require(not e.db.execute("SELECT 1 FROM lab_leases").fetchone(), "check leases")
        protected = {
            row[0]
            for row in e.db.execute(
                "SELECT digest FROM lab_objects WHERE scope=?", (ns,)
            )
        }
        for (raw,) in e.db.execute("SELECT body FROM lab_runs WHERE scope=?", (ns,)):
            run = json.loads(raw)
            require(
                run["status"] in {"COMPLETED", "FAILED", "CANCELLED"}, "unfinished jobs"
            )
            protected.update([run["digest"], run["checkpoint"]])
        cutoff = time.time() - GRACE
        directory = reg.path_for(e.root, ns, "0" * 64).parent
        plan = []
        for path in directory.iterdir():
            if path.name in protected or not re.fullmatch("[0-9a-f]{64}", path.name):
                continue
            stat = path.lstat()
            if stat.st_mtime >= cutoff:
                continue
            verify_orphan(e, ns, path.name)
            plan.append((path.name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        fingerprint = reg.sha(reg.encode([ns, sorted(plan)]))
        if expected is not None:
            require(expected == fingerprint and reg.scope(e, pid) == ns, "plan changed")
            for digest, inode, size, mtime in plan:
                path = reg.path_for(e.root, ns, digest)
                s = path.lstat()
                require(
                    (s.st_ino, s.st_size, s.st_mtime_ns) == (inode, size, mtime),
                    "changed blob",
                )
                verify_orphan(e, ns, digest)
                path.unlink()
            if plan:
                e.emit(
                    "LAB_GC", source="lab", project=pid, payload={"count": len(plan)}
                )
        return {
            "plan": fingerprint,
            "count": len(plan),
            "bytes": sum(item[2] for item in plan),
            "applied": expected is not None,
        }


def main():
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        if args.apply:
            require(sys.stdin.isatty(), "terminal required")
        expected = (
            input("Confirm reviewed garbage collection digest: ")
            if args.apply
            else None
        )
        print(json.dumps(collect(Store(load()), args.project, expected)))
    except (ValueError, OSError, RuntimeError, KeyError):
        parser.error("collection denied")


if __name__ == "__main__":
    main()
