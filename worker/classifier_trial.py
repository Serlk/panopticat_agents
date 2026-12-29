"""Prospective Pilot A and shared numeric holdout history for Pilots A and B. Uses the Lab ledger, CAS and CPU leases."""

import secrets
import time
from contextlib import contextmanager
from typing import get_args

from . import lab_capacity, lab_pilots, lab_trials, lab_workloads, routing
from . import lab_registry as reg
from .lab_trials import claim
from .policy import require
from .profiles import Category

KIND = "classifier_trial"
PROTOCOL = "category-rule-v1"
LIMIT = 16384
EXPOSED = "category-exploration"
CATEGORIES = frozenset(get_args(Category))


def applies(dataset):
    return (
        dataset.get("method") == "linear"
        and (dataset.get("benchmark") or {}).get("target") in CATEGORIES
    )


def criteria():
    return {
        "minimum_groups": lab_pilots.MIN_GROUPS,
        "both_classes": True,
        "decision_threshold": 0.5,
        "rule": {kind: routing.default_category(kind) for kind in lab_pilots.KINDS},
        "baseline_gate": "f1_gt_accuracy_ge_loss_le_ln2",
        "incumbent_gate": "f1_ge_accuracy_ge_loss_le_strict_f1_or_loss",
    }


def prefix(dataset):
    return "rank1:" if dataset.get("method") == "rerank" else "cat1:"


def tokens(ns, dataset, rows):
    """Private, project-local overlap checks, independent of order and labels."""

    def tag(kind, value):
        return prefix(dataset) + reg.sha(reg.encode([ns, kind, value]))

    result = {tag("content", dataset["digest"])}
    result.update(
        tag("source", x) for x in [dataset["source_sha256"], *dataset["lineage"]]
    )
    for _, group, x, _ in rows:
        result.add(tag("group", group))
        result.add(tag("vector", [round(v * 1e6) for v in x]))
    return sorted(result)


def marker(dataset):
    return (
        prefix(dataset)
        + "seen:"
        + reg.sha(
            reg.encode([dataset[k] for k in ("digest", "source_sha256", "lineage")])
        )
    )


def exposure_source(dataset):
    # A missing benchmark on a numeric training import cannot exempt its rows.
    return (
        dataset.get("method") == "rerank"
        or dataset.get("method") == "linear"
        and (not dataset.get("benchmark") or applies(dataset))
    )


def expose(e, ns, dataset, rows):
    if exposure_source(dataset):
        claim(e, ns, tokens(ns, dataset, rows) + [marker(dataset)], EXPOSED)


def reserve_ranking(e, ns, tags, comparison):
    """The release comparison owns the sample before any score is computed."""
    require(
        not e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag='rank1:legacy-unknown'",
            (ns,),
        ).fetchone(),
        "legacy review required",
    )
    from . import lab_exposure

    lab_exposure.require_current(e, ns, "rerank")
    claim(e, ns, tags, comparison, exclusive=True)


def check_ranking(e, ns, comparison, expected):
    held = e.db.execute(
        "SELECT tag FROM lab_holdouts WHERE scope=? AND trial=? AND trial!='category-exploration' AND tag GLOB 'rank1:*' ORDER BY tag",
        (ns, comparison),
    )
    require(
        expected and reg.sha(reg.encode([r[0] for r in held])) == expected,
        "missing ranking reservations",
    )


def load(e, ns, key):
    return lab_trials.load(e, ns, key, KIND, PROTOCOL, LIMIT)


def transition(e, pid, ns, obj, state, result=None):
    return lab_trials.transition(e, pid, ns, KIND, obj, state, result)


def check_expiry(e, ns, binding):
    refs = [
        (binding["training"], binding["training_version"]),
        (binding["dataset"], binding["version"]),
    ]
    if binding["active_id"]:
        old = reg.fetch(e, ns, "model", binding["active_id"], 1)
        check = old["evaluation"]
        refs.extend(
            [
                (old["dataset"], old["dataset_version"]),
                (check["dataset"], check["version"]),
            ]
        )
    grants = [reg.fetch(e, ns, "dataset", key, version) for key, version in refs]
    require(
        all(g["status"] == "READY" and "evaluate" in g["purposes"] for g in grants)
        and time.time() < min(g["expires"] for g in grants),
        "expired grant",
    )


def registration(e, pid, ns, binding, captured, rows, *, declare, expected):
    from . import lab_exposure
    from . import lab_release as release

    model, _train, test, _old = captured
    tags = tokens(ns, test, rows)
    key = reg.sha(reg.encode([PROTOCOL, ns, test["digest"]]))
    if declare and not load(e, ns, key)[0]:
        lab_exposure.prepare(e, pid, ns, "linear")
    with e.transaction():
        e.assert_current()
        require(
            reg.scope(e, pid) == ns
            and captured
            == release.inputs(e, pid, ns, model["id"], test["id"], test["version"]),
            "inputs changed",
        )
        require(lab_pilots.stamp() == binding["algorithm"], "scorer changed")
        prior, obj = load(e, ns, key)
        plan = {
            "protocol": PROTOCOL,
            "id": key,
            "scope": ns,
            "binding": binding,
            "inputs": reg.sha(reg.encode(captured)),
            "criteria": criteria(),
            "claims": reg.sha(reg.encode(tags)),
            "samples": len(rows),
            "groups": len({r[1] for r in rows}),
            "created": prior["created"] if prior else time.time(),
        }
        raw = reg.encode(plan)
        if prior is None:
            require(
                declare and expected is None and len(raw) <= LIMIT,
                "register classifier first",
            )
            require(
                not e.db.execute(
                    "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag='cat1:legacy-unknown'",
                    (ns,),
                ).fetchone(),
                "legacy review required",
            )
            lab_exposure.require_current(e, ns, "linear")
            claim(e, ns, tags, key, exclusive=True)
            obj = {
                "id": key,
                "version": 1,
                "digest": reg.put(e.root, ns, raw),
                "created": plan["created"],
                "status": "READY",
            }
            reg.register(e, pid, ns, KIND, obj)
        else:
            require(
                reg.encode(prior) == raw and obj["status"] != "HISTORICAL",
                "plan changed",
            )
        check_claims(e, ns, plan)
        require(declare or expected == obj["digest"], "wrong classifier receipt")
        check_expiry(e, ns, binding)
    return plan, obj


def check_claims(e, ns, plan):
    rows = e.db.execute(
        "SELECT tag FROM lab_holdouts WHERE scope=? AND trial=? AND trial!='category-exploration' AND tag GLOB 'cat1:*' ORDER BY tag",
        (ns, plan["id"]),
    )
    require(
        reg.sha(reg.encode([r[0] for r in rows])) == plan["claims"],
        "missing reservations",
    )


def reference(plan, obj):
    return {"id": plan["id"], "digest": obj["digest"], "registered_at": plan["created"]}


def finish(e, pid, ns, obj, result):
    plan, _ = load(e, ns, obj["id"])
    check_claims(e, ns, plan)
    transition(
        e, pid, ns, obj, "RECORDED", {"id": result["id"], "digest": result["digest"]}
    )


def verify(e, ns, row):
    report = row["report"]
    ref = report["trial"]
    plan, obj = load(e, ns, ref["id"])
    require(
        obj
        and obj["status"] == "RECORDED"
        and ref == reference(plan, obj)
        and plan["created"] <= report["created"]
        and plan["criteria"] == criteria()
        and obj["result"] == {"id": row["id"], "digest": row["digest"]}
        and row["id"] == reg.sha(reg.encode(plan["binding"] | {"trial": ref}))
        and all(report.get(k) == v for k, v in plan["binding"].items()),
        "invalid classifier evidence",
    )


@contextmanager
def execution(e, pid, ns, plan, obj, check):
    """A crash after STARTED spends the sample, even without an archived report."""
    if obj["status"] == "RECORDED":
        yield obj
        return
    with e.lock("capacity"), e.lock("slot-0"):
        with e.transaction():
            e.assert_current()
            latest, stored = load(e, ns, obj["id"])
            require(
                plan == latest and stored["digest"] == obj["digest"], "trial changed"
            )
            if stored["status"] == "STARTED":
                stored = transition(e, pid, ns, stored, "INTERRUPTED")
        require(
            stored["status"] == "READY" and not lab_capacity.blocked(e),
            "busy or consumed",
        )
        with lab_workloads.worker(
            e, "slot-0", secrets.token_hex(16), "INFERENCE", external_project=pid
        ):
            with e.transaction():
                check()
                check_claims(e, ns, plan)
                started = transition(e, pid, ns, stored, "STARTED")
                check_expiry(e, ns, plan["binding"])
            try:
                yield started
            except Exception:
                if not e.db.in_transaction:
                    with e.transaction():
                        _, current = load(e, ns, obj["id"])
                        if current == started:
                            transition(e, pid, ns, started, "INTERRUPTED")
                raise


def public(e, ns):
    """Bounded operator projection. Never return tags, samples or source paths."""
    out = []
    for (key,) in e.db.execute(
        """SELECT id FROM lab_objects WHERE scope=? AND kind=?
        ORDER BY json_extract(body,'$.created') DESC LIMIT 30""",
        (ns, KIND),
    ):
        try:
            plan, obj = load(e, ns, key)
            b = plan["binding"]
            train = reg.permissions(
                reg.fetch(e, ns, "dataset", b["training"], b["training_version"])
            )
            test = reg.permissions(
                reg.fetch(e, ns, "dataset", b["dataset"], b["version"])
            )
            require(
                train["train"]
                and train["evaluate"]
                and test["evaluate"]
                and train["digest"] == b["training_digest"]
                and test["digest"] == b["test_digest"],
                "rights",
            )
            if obj["status"] != "HISTORICAL":
                check_expiry(e, ns, b)
            item = reference(plan, obj) | {
                k: b[k] for k in ("model", "dataset", "version", "active_id")
            }
            item.update(
                status=obj["status"],
                target=b["benchmark"]["target"],
                groups=plan["groups"],
                samples=plan["samples"],
                criteria=plan["criteria"],
            )
            if item["status"] == "RECORDED":
                row = reg.fetch(e, ns, "comparison", obj["result"]["id"], 1)
                verify(e, ns, row)
                report = row["report"]
                require(
                    reg.read(e.root, ns, row["digest"]) == reg.encode(report),
                    "bad report",
                )
                item.update(
                    verdict=report["status"],
                    cpu_ms=report["cpu_ms"],
                    process_peak_rss_bytes=report["process_peak_rss_bytes"],
                    comparison=row["id"],
                )
            elif item["status"] == "READY":
                model = reg.fetch(e, ns, "model", b["model"], 1)
                from .lab_release import active

                old = active(e, ns, "linear")
                require(
                    plan["inputs"] == reg.sha(reg.encode([model, train, test, old]))
                    and plan["criteria"] == criteria()
                    and b["algorithm"] == lab_pilots.stamp(),
                    "stale",
                )
            out.append(item)
        except (ValueError, TypeError, OSError, KeyError, IndexError, RecursionError):
            out.append({"id": key, "status": "BLOCKED"})
    return out
