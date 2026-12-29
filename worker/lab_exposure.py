"""Incremental, project-local reconciliation of numeric Lab holdouts.

lab_objects is authoritative, including writes by builds predating reservations.
Only object keys are queued. Scoring never starts with a non-empty backlog.
"""

import json
import time

from . import classifier_trial as trial
from . import lab_registry as reg
from .policy import require

PAGE = 32
KINDS = ("comparison", "paired_benchmark", "paired_plan", "dataset")
PREFIX = {"linear": "cat1:", "rerank": "rank1:"}


def _has(e, ns, tag):
    return (
        e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=?", (ns, tag)
        ).fetchone()
        is not None
    )


def _seeded(e, ns, method):
    return (
        e.db.execute(
            "SELECT 1 FROM lab_exposure_scopes WHERE scope=? AND method=? AND step=?",
            (ns, method, len(KINDS)),
        ).fetchone()
        is not None
    )


def _seed_page(e, ns, method):
    # The insert/update triggers are already collecting changes behind the
    # cursor, including keys earlier than the current bootstrap page.
    e.db.execute(
        "INSERT OR IGNORE INTO lab_exposure_scopes(scope,method) VALUES(?,?)",
        (ns, method),
    )
    step, key, version = e.db.execute(
        "SELECT step,last_id,last_version FROM lab_exposure_scopes WHERE scope=? AND method=?",
        (ns, method),
    ).fetchone()
    kind = KINDS[step]
    keys = e.db.execute(
        """SELECT id,version FROM lab_objects WHERE scope=? AND kind=?
        AND (id,version)>(?,?) ORDER BY id,version LIMIT 256""",
        (ns, kind, key, version),
    ).fetchall()
    e.db.executemany(
        "INSERT OR IGNORE INTO lab_exposure_pending VALUES(?,?,?,?,?)",
        ((ns, method, kind, i, v) for i, v in keys),
    )
    if len(keys) < 256:
        step, key, version = step + 1, "", 0
    else:
        key, version = keys[-1]
    e.db.execute(
        "UPDATE lab_exposure_scopes SET step=?,last_id=?,last_version=? WHERE scope=? AND method=?",
        (step, key, version, ns, method),
    )


def current(e, ns, method):
    return (
        _seeded(e, ns, method)
        and not e.db.execute(
            "SELECT 1 FROM lab_exposure_pending WHERE scope=? AND method=? LIMIT 1",
            (ns, method),
        ).fetchone()
    )


def require_current(e, ns, method):
    """Call under the same BEGIN IMMEDIATE that will reserve the sample."""
    require(
        e.db.in_transaction and current(e, ns, method),
        "history changed before reservation",
    )


def inventory(e, ns, method, controls):
    """Read only the tags reproducible from the visible versions' metadata.

    A missing tag cannot prove independence of rows, groups or features.
    One batch per method, never one database query per pair.
    """
    fence = PREFIX[method] + "legacy-unknown"
    keys = [
        trial.tokens(ns, d, []) + [trial.marker(d), _measured(method, d["digest"])]
        for d in controls
    ]
    tags = {tag for group in keys for tag in group}
    tags.add(fence)
    owners = dict(
        e.db.execute(
            """SELECT tag,trial FROM lab_holdouts
        WHERE scope=? AND tag IN (SELECT value FROM json_each(?))""",
            (ns, json.dumps(sorted(tags))),
        )
    )
    history = (
        "BLOCKED"
        if fence in owners
        else "CURRENT"
        if current(e, ns, method)
        else "PENDING"
    )

    def disposition(group):
        held = {owners[t] for t in group if t in owners}
        if held - {trial.EXPOSED}:
            return "reserved"
        if held:
            return "exposed"
        return "clear" if history == "CURRENT" else "unchecked"

    return history, [disposition(group) for group in keys]


def _page(e, ns, method):
    # Bound both count and the size of any individual registry record.
    return [
        tuple(row)
        for row in e.db.execute(
            """SELECT p.kind,p.id,p.version,o.digest,
            CASE WHEN length(CAST(o.body AS blob))<=65536 THEN o.body END
        FROM lab_exposure_pending p LEFT JOIN lab_objects o
        ON o.scope=p.scope AND o.kind=p.kind AND o.id=p.id AND o.version=p.version
        WHERE p.scope=? AND p.method=?
        ORDER BY p.kind,p.id,p.version LIMIT ?""",
            (ns, method, PAGE),
        )
    ]


def _measurement(e, ns, method, kind, obj):
    if kind == "comparison":
        report = obj["report"]
        if "trial" in report:
            return None
        target = report["target"]
    else:
        if kind == "paired_plan":
            if obj["status"] == "READY":
                return None
            if obj["status"] == "HISTORICAL" and "result" not in obj:
                # Restore archives even unexecuted plans. Only a sole, matching
                # registration can establish that the holdout was never opened.
                events = e.db.execute(
                    """SELECT status,version,digest FROM lab_history
                    WHERE scope=? AND kind='paired_plan' AND id=? ORDER BY seq LIMIT 2""",
                    (ns, obj["id"]),
                ).fetchall()
                if len(events) == 1 and tuple(events[0]) == (
                    "READY",
                    obj["version"],
                    obj["digest"],
                ):
                    return None
        report = json.loads(
            reg.read(e.root, ns, obj["digest"]), object_pairs_hook=reg.unique
        )
        target = report["benchmark"]["target"]
    if target not in ({"fusion_relevance"} if method == "rerank" else trial.CATEGORIES):
        return None
    digest = report["test_digest"]
    require(isinstance(digest, str) and len(digest) == 64, "invalid prior dataset")
    return digest


def _measured(method, digest):
    return PREFIX[method] + "measured:" + digest


def _record(e, target, ns, method, digest):
    tag = _measured(method, digest)
    require(
        e.db.execute(
            """SELECT 1 FROM lab_objects WHERE scope=? AND digest=? AND kind='dataset'
        AND json_extract(body,'$.method')=? AND json_extract(body,'$.rows')>0
        AND (?='rerank' OR json_extract(body,'$.benchmark') IS NULL OR
             json_extract(body,'$.benchmark.target') IN (SELECT value FROM json_each(?)))
        LIMIT 1""",
            (ns, digest, method, method, json.dumps(sorted(trial.CATEGORIES))),
        ).fetchone(),
        "missing prior dataset",
    )
    if _has(target, ns, tag):
        return
    trial.claim(target, ns, [tag], trial.EXPOSED)
    if target is e:
        # A previous page may have seen this alias before its first measurement.
        e.db.execute(
            """INSERT OR IGNORE INTO lab_exposure_pending
            SELECT scope,?,kind,id,version FROM lab_objects
            WHERE scope=? AND kind='dataset' AND digest=?""",
            (method, ns, digest),
        )


def _dataset(e, target, ns, method, data):
    if (
        data.get("method") != method
        or not trial.exposure_source(data)
        or not data.get("rows")
        or _has(target, ns, trial.marker(data))
    ):
        return None
    if "train" not in data["purposes"] and not _has(
        target, ns, _measured(method, data["digest"])
    ):
        return None
    require(reg.permissions(data)["evaluate"], "prior benchmark rights unavailable")
    rows = json.loads(reg.read(e.root, ns, data["digest"]))
    return trial.tokens(ns, data, rows) + [trial.marker(data)]


def _inspect(e, target, ns, method, page):
    # Prepare at most one expensive dataset per page, outside the live writer.
    receipts = []
    for kind, key, version, digest, body in page:
        # Do not retire a dataset inspected before the measurement in the
        # same batch made its digest relevant.
        if kind != page[0][0]:
            break
        require(body, "missing or excessive prior evidence")
        obj = json.loads(body, object_pairs_hook=reg.unique)
        require(
            (obj["id"], obj["version"], obj["digest"]) == (key, version, digest),
            "unbound prior evidence",
        )
        if kind == "dataset":
            tags = _dataset(e, target, ns, method, obj)
            receipts.append((None, tags, obj.get("expires")))
            if tags:
                break
        else:
            receipts.append((_measurement(e, ns, method, kind, obj), None, None))
    return receipts


def _apply(e, target, ns, method, page, receipts):
    for (kind, key, version, _, _), (digest, tags, expires) in zip(
        page, receipts, strict=True
    ):
        if digest:
            _record(e, target, ns, method, digest)
        if tags:
            require(time.time() < expires, "prior benchmark rights unavailable")
            # Import evidence only. A past observation can overlap an existing
            # reservation. Never replace that owner's tags or issue a new grant.
            target.db.executemany(
                "INSERT OR IGNORE INTO lab_holdouts VALUES(?,?,?)",
                ((ns, tag, trial.EXPOSED) for tag in tags),
            )
        if target is e:
            e.db.execute(
                """DELETE FROM lab_exposure_pending WHERE scope=? AND method=?
                AND kind=? AND id=? AND version=?""",
                (ns, method, kind, key, version),
            )


def prepare(e, pid, ns, method):
    with e.lock("lab-exposure-" + ns):
        while not _seeded(e, ns, method):
            with e.transaction():
                e.assert_current()
                require(reg.scope(e, pid) == ns, "changed project")
                _seed_page(e, ns, method)
        while page := _page(e, ns, method):
            receipts = _inspect(e, e, ns, method, page)
            page = page[: len(receipts)]
            with e.transaction():
                e.assert_current()
                require(
                    reg.scope(e, pid) == ns
                    and _seeded(e, ns, method)
                    and page == _page(e, ns, method)[: len(page)],
                    "history changed during reconciliation",
                )
                _apply(e, e, ns, method, page, receipts)


def preserve_history(current, restored):
    """Restore holds the maintenance locks. Never modify the outgoing registry."""
    restored.db.execute("DELETE FROM lab_exposure_scopes")
    restored.db.execute("DELETE FROM lab_exposure_pending")
    for (ns,) in current.db.execute(
        """SELECT DISTINCT scope FROM lab_objects
        WHERE kind IN ('comparison','paired_benchmark','paired_plan','dataset')"""
    ):
        for method, prefix in PREFIX.items():
            try:
                # Evidence first, then all dataset aliases, including rows absent
                # from the restored branch. Stream one object at a time.
                for kind in KINDS:
                    for row in current.db.execute(
                        """SELECT kind,id,version,digest,
                        CASE WHEN length(CAST(body AS blob))<=65536 THEN body END FROM lab_objects
                        WHERE scope=? AND kind=?""",
                        (ns, kind),
                    ):
                        page = [tuple(row)]
                        receipts = _inspect(current, restored, ns, method, page)
                        _apply(current, restored, ns, method, page, receipts)
            except (
                ValueError,
                TypeError,
                KeyError,
                OSError,
                RecursionError,
                IndexError,
            ):
                trial.claim(restored, ns, [prefix + "legacy-unknown"], trial.EXPOSED)
