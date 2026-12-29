"""Owner-only replay of one completed Lab evaluation. Never execute a scorer."""

import json
import math
import time
from contextlib import closing

from . import (
    adapter_trial,
    classifier_trial,
    lab_artifacts,
    lab_hypothesis,
    lab_paired,
    lab_release,
    lab_trials,
    monitor_history,
    profiles,
    rag_reports,
    rag_trial,
    skill_trial,
    strata_costs,
    strata_series,
)
from . import lab_registry as reg
from .policy import require
from .store import Store

# Only the final entry binds a report to the completed trial. Report publication
# and plan completion can have identical timestamps but different sequence IDs.
KINDS = (
    classifier_trial.KIND,
    adapter_trial.KIND,
    rag_trial.KIND,
    skill_trial.KIND,
    lab_hypothesis.KIND,
    strata_costs.KIND,
)
EVENTS = {"LAB_" + kind.upper() + "_RECORDED": kind for kind in KINDS}


def reference(pid, binding, version, item):
    return reg.sha(
        reg.encode(
            [
                pid,
                binding,
                version,
                item["id"],
                item["event"],
                item["at"],
                item["artifact_id"],
                item["version"],
                item["digest"],
            ]
        )
    )


def comparison(name, left, right):
    require(
        all(
            type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 2**53 - 1
            for x in (left, right)
        ),
        "invalid measurements",
    )
    return {"metric": name, "baseline": left, "candidate": right}


def result(samples, verdict, rows, **extra):
    require(
        type(samples) is int
        and 0 < samples < 2**31
        and rows
        and verdict
        in {
            "MET",
            "NOT_MET",
            "REVIEW_REQUIRED",
            "PASSED",
            "NOT_IMPROVED",
            "INCONCLUSIVE",
            "OBSERVED",
        },
        "invalid observation",
    )
    return {"samples": samples, "verdict": verdict, "rows": rows, **extra}


def publication(reader, ns, event, kind, key, digest, status, version=1):
    rows = reader.db.execute(
        """SELECT seq,at,digest,status FROM lab_history
        WHERE scope=? AND kind=? AND id=? AND version=? AND seq>? AND seq<? ORDER BY seq LIMIT 2""",
        (ns, kind, key, version, event["started_seq"], event["seq"]),
    ).fetchall()
    require(
        len(rows) == 1
        and event["started_seq"] < rows[0][0] < event["seq"]
        and event["started_at"] <= rows[0][1] <= event["at"]
        and tuple(rows[0][2:]) == (digest, status),
        "publication outside slice",
    )
    obj = reg.fetch(reader, ns, kind, key, version)
    require(
        obj["digest"] == digest
        and obj["id"] == key
        and obj["version"] == version
        and obj["status"] == status,
        "changed publication",
    )
    return obj


def classifier(reader, pid, ns, event, obj):
    plan, _ = classifier_trial.load(reader, ns, event["id"])
    ref = obj["result"]
    key, sha = ref["id"], ref["digest"]
    row = reg.fetch(reader, ns, "comparison", key, 1)
    report = row["report"]
    require(
        report["trial"] == classifier_trial.reference(plan, obj),
        "wrong classifier plan",
    )
    publication(reader, ns, event, "comparison", key, sha, report["status"])
    require(
        reg.read(reader.root, ns, sha) == reg.encode(report)
        and report["created"] <= event["at"],
        "changed comparison",
    )
    classifier_trial.verify(reader, ns, row)
    classifier_trial.check_claims(reader, ns, plan)
    classifier_trial.check_expiry(reader, ns, report)
    train = reg.permissions(
        reg.fetch(reader, ns, "dataset", report["training"], report["training_version"])
    )
    test = reg.permissions(
        reg.fetch(reader, ns, "dataset", report["dataset"], report["version"])
    )
    require(
        train["project"] == test["project"] == pid
        and train["train"]
        and train["evaluate"]
        and test["evaluate"]
        and train["digest"] == report["training_digest"]
        and test["digest"] == report["test_digest"],
        "withdrawn",
    )
    grants = [train, test]
    if report["active_id"]:
        old = reg.fetch(reader, ns, "model", report["active_id"], 1)
        require(old["digest"] == report["active_digest"], "incumbent changed")
        check = old["evaluation"]
        grants.extend(
            [
                reg.fetch(
                    reader, ns, "dataset", old["dataset"], old["dataset_version"]
                ),
                reg.fetch(reader, ns, "dataset", check["dataset"], check["version"]),
            ]
        )
    rows = [
        comparison(k, report["baseline"][k], report["candidate"][k])
        for k in ("f1", "accuracy")
    ]
    return result(report["samples"], report["status"], rows, report=sha), min(
        g["expires"] for g in grants
    )


def adapter(reader, pid, ns, event, obj):
    key = event["id"]
    saved = adapter_trial.inspect_trial(reader, pid, ns, key)
    record = saved["result"]
    sha = record["digest"]
    publication(reader, ns, event, adapter_trial.REPORT, key, sha, "RECORDED")
    require(record["created"] <= event["at"], "future sample")
    base = saved["base"]
    model = reg.fetch(reader, ns, "model", saved["model"], 1)
    expires = min(
        reg.fetch(reader, ns, kind, key, v)["expires"]
        for kind, key, v in (
            ("base", base["id"], base["version"]),
            ("dataset", saved["dataset"], saved["version"]),
            ("dataset", model["dataset"], model["dataset_version"]),
        )
    )
    m = record["measurements"]
    rows = [
        comparison(k, m["baseline"][k], m["candidate"][k]) for k in ("exact", "nll")
    ]
    return result(m["samples"], record["outcome"], rows, report=sha), expires


def paired(reader, pid, ns, event, obj):
    ref = obj["result"]
    key, sha = ref["id"], ref["digest"]
    publication(reader, ns, event, lab_paired.KIND, key, sha, "RECORDED")
    plan, _ = lab_hypothesis.load(reader, ns, event["id"])
    data = lab_paired.replay(reader, ns, plan, obj)
    arms, test = lab_paired.capture(
        reader, pid, ns, lab_paired.Request.model_validate(data["request"])
    )
    require(
        lab_paired.binding(arms, test) == plan.binding
        and data["measured_at"] <= event["at"],
        "inputs changed",
    )
    a, b = data["a"], data["b"]
    rows = [comparison(data["metric"], a["score"], b["score"])]
    rows.extend(comparison(k, a[k], b[k]) for k in ("p50_ms", "p95_ms"))
    if scores := data.get("secondary_scores"):
        rows.extend(
            comparison(k, scores[k]["a"], scores[k]["b"])
            for k in lab_paired.secondary(data["metric"], data["benchmark"]["target"])
        )
    return result(
        data["rows"], data["decision"]["verdict"], rows, report=sha
    ), lab_paired.expiry(arms, test)


def ranker_expiry(reader, pid, ns, event):
    """Use the archived admission, not whichever ranker is active today."""
    from . import lab_jobs, rag_shadow

    plan, _ = rag_trial.load(reader, ns, event["id"])
    pilot = plan["pilot"]
    matches = reader.db.execute(
        """SELECT id FROM lab_objects WHERE scope=? AND kind='model'
        AND version=? AND digest=? LIMIT 2""",
        (ns, pilot["model_version"], pilot["model_digest"]),
    ).fetchall()
    require(len(matches) == 1, "ambiguous model")
    model = reg.fetch(reader, ns, "model", matches[0][0], pilot["model_version"])
    require(
        model["status"] in {"ACTIVE", "RETIRED"} and model["architecture"] == "rerank",
        "invalid ranker",
    )
    check = model["evaluation"]
    _, train = lab_release.eligible_metadata(reader, pid, model, serving=True)
    test = reg.permissions(
        reg.fetch(reader, ns, "dataset", check["dataset"], check["version"])
    )
    require(
        test["evaluate"] and not test["train"] and test["digest"] == check["digest"],
        "test withdrawn",
    )
    # The admission fingerprint was calculated with status ACTIVE. Only that
    # historical field may differ after retirement. No lifecycle mutation.
    historical = (
        ns,
        model | {"status": "ACTIVE"},
        train,
        test,
        lab_jobs.get(reader, model["id"]),
        reg.fetch(reader, ns, "comparison", check["comparison"], 1),
    )
    require(
        rag_shadow.binding(historical, pilot["agent_rag"]) == pilot, "changed admission"
    )
    return min(test["expires"], train["expires"])


def atlas(reader, ns, stamp, event, obj):
    archive = obj["report"]
    sha, version = archive["digest"], archive["version"]
    require(type(version) is int and version > 0, "invalid version")
    meta = publication(
        reader, ns, event, rag_reports.KIND, rag_reports.KEY, sha, "OBSERVED", version
    )
    meta.pop("digest")
    data = json.loads(reg.read(reader.root, ns, sha), object_pairs_hook=reg.unique)
    require(
        stamp
        and stamp == obj["policy"] == meta["policy"]
        and not obj.get("historical")
        and meta["registration"] == event["id"]
        and meta["created"] <= event["at"]
        and data["scope"] == ns
        and data["kind"] == rag_reports.KIND
        and data["meta"] == meta,
        "wrong report",
    )
    report = data["report"]
    rag_trial.verify_archive(reader, ns, meta, sha, report)
    trial = report["trial"]
    mode = trial["candidate"]
    require(mode in ("guarded", "budget", "rerank"), "unknown strategy")
    a, b = (
        (report["baseline"], report["candidate"])
        if mode == "rerank"
        else (report["arms"]["current"], report["arms"][mode])
    )
    rows = [
        comparison(k, a["scores"][k], b["scores"][k])
        for k in ("ndcg_at_k", "recall_at_k")
    ]
    if mode == "budget":
        budget = report["budget"]
        rows.append(
            comparison("bytes", budget["baseline_bytes"], budget["candidate_bytes"])
        )
    if mode == "guarded":
        rows.append(comparison("false_hits", a["false_hits"], b["false_hits"]))
    require(type(report["k"]) is int and 1 <= report["k"] <= 100, "invalid k")
    return result(
        report["positives"],
        trial["verdict"],
        rows,
        report=sha,
        k=report["k"],
        strategy=mode,
    )


def skills(reader, ns, stamp, event, obj):
    key = event["id"]
    plan, _ = skill_trial.load(reader, ns, key)
    require(stamp and plan["policy"] == obj["policy"] == stamp, "changed policy")
    sha = obj["result"]
    publication(reader, ns, event, skill_trial.REPORT, key, sha, "OBSERVED")
    arms = skill_trial.public(reader, plan, obj)["metrics"]["arms"]
    candidate = "hybrid" if "hybrid" in arms else "lexical"
    rows = [
        comparison(k, arms["policy"][k], arms[candidate][k])
        for k in ("exact", "irrelevant", "additional_bytes")
    ]
    return result(plan["cases"], "OBSERVED", rows, report=sha, strategy=candidate)


def strata(reader, ns, event, obj):
    key = event["id"]
    salt = reader.db.execute("SELECT salt FROM rag_meter WHERE id=1").fetchone()[0]
    plan, _ = lab_trials.load(
        reader, ns, key, strata_costs.KIND, strata_series.PAIR, 4096, body_limit=16384
    )
    metrics = obj["result"]["metrics"]
    state, verified = strata_series.observe(
        reader,
        ns,
        salt,
        {
            "id": key,
            "binding": plan["binding"],
            "control": metrics["retrieval"] == "NO_EVIDENCE_CONTROL",
        },
        [],
    )
    if state != "paired":
        require(state in ("empty_control", "miss"), "invalid case")
        return {"samples": 1, "verdict": "OBSERVED", "rows": [], "strategy": state}
    arms = verified["arms"]

    def correct(first):
        return [
            int(arms[mode][first]["outcome"] in ("EXACT", "CORRECT_REFUSAL"))
            for mode in strata_costs.MODES
        ]

    rows = [
        comparison("first", *correct(0)),
        comparison("final", *correct(-1)),
        comparison(
            "elapsed_ms",
            *(
                round(sum(c["ms"] for c in arms[mode]), 3)
                for mode in strata_costs.MODES
            ),
        ),
    ]
    return result(1, "OBSERVED", rows)


def inspect(cfg, pin, pid, binding, event):
    ns, stamp = binding
    reader = Store(cfg, read_only=True)
    with closing(reader.db), lab_release.snapshot(reader):
        require(
            monitor_history.identity(reader.root / "state.sqlite") == pin
            and reg.scope(reader, pid) == ns,
            "database replaced",
        )
        high = latest(reader, ns)
        kind, key = event["kind"], event["id"]
        audit = reader.db.execute(
            """SELECT seq,at,status,version,digest FROM lab_history
              WHERE scope=? AND kind=? AND id=? ORDER BY seq LIMIT 4""",
            (ns, kind, key),
        ).fetchall()
        require(
            [r[2] for r in audit] == ["READY", "STARTED", "RECORDED"]
            and all(r[3] == 1 and r[4] == event["digest"] for r in audit)
            and 0 < audit[0][1] <= audit[1][1] <= audit[2][1] == event["at"]
            and audit[2][0] == event["seq"],
            "invalid sequence",
        )
        event = event | {"started_seq": audit[1][0], "started_at": audit[1][1]}
        obj = reg.fetch(reader, ns, kind, key, 1)
        require(
            obj["status"] == "RECORDED"
            and obj["digest"] == event["digest"]
            and obj["version"] == 1
            and obj["id"] == key,
            "trial changed",
        )
        expiry = math.inf
        if kind == classifier_trial.KIND:
            data, expiry = classifier(reader, pid, ns, event, obj)
        elif kind == adapter_trial.KIND:
            data, expiry = adapter(reader, pid, ns, event, obj)
        elif kind == lab_hypothesis.KIND:
            data, expiry = paired(reader, pid, ns, event, obj)
        elif kind == rag_trial.KIND:
            data = atlas(reader, ns, stamp, event, obj)
            if data["strategy"] == "rerank":
                expiry = ranker_expiry(reader, pid, ns, event)
        elif kind == skill_trial.KIND:
            data = skills(reader, ns, stamp, event, obj)
        else:
            require(kind == strata_costs.KIND, "unsupported")
            data = strata(reader, ns, event, obj)
        reader.assert_current()
        return data, high, expiry


def latest(e, ns):
    return e.db.execute(
        "SELECT max(seq) FROM lab_history WHERE scope=?", (ns,)
    ).fetchone()[0]


async def read(e, pid, cursor):
    from . import lab_replay

    token = lab_replay.resume(cursor, None)
    require(
        token.get("evaluation") and not e.db.in_transaction, "missing result reference"
    )
    at, rank, upper = token["last"]
    seq = upper - 1
    require(
        rank == 0 and at == token["before"] and 0 < seq <= token["high"][0],
        "invalid position",
    )
    e.assert_current()
    binding = lab_artifacts.history_binding(e, pid)
    version = profiles.stored(e, pid)[0]
    row = e.db.execute(
        """SELECT id,kind,digest FROM lab_history WHERE seq=? AND scope=?
                    AND at=? AND version=1 AND status='RECORDED'""",
        (seq, binding[0], at),
    ).fetchone()
    require(row and row[1] in KINDS, "unknown event")
    key, kind, digest = row
    item = {
        "id": -seq,
        "artifact_id": key,
        "event": f"LAB_{kind.upper()}_RECORDED",
        "at": at,
        "version": 1,
        "digest": digest,
    }
    require(
        reference(pid, binding, version, item) == token["evaluation"],
        "different result",
    )
    event = {"seq": seq, "id": key, "kind": kind, "at": at, "digest": digest}

    def current():
        e.assert_current()
        require(
            not e.db.in_transaction
            and profiles.stored(e, pid)[0] == version
            and lab_artifacts.history_binding(e, pid) == binding,
            "project changed",
        )
        if kind == strata_costs.KIND:
            require(e.providers.strata_allowed(pid, shared=False), "access withdrawn")

    current()
    readers = getattr(e, "experience_readers", 0)
    require(readers < 2, "history busy")
    e.experience_readers = readers + 1
    try:
        data, high, expiry = await monitor_history.offload(
            inspect,
            e.cfg.model_copy(deep=True),
            monitor_history.identity(e.root / "state.sqlite"),
            pid,
            binding,
            event,
        )
        current()
        require(latest(e, binding[0]) == high and time.time() < expiry, "lab changed")
        return data | {"event": -seq, "kind": kind}
    finally:
        e.experience_readers -= 1
