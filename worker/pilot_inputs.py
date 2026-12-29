"""Owner-only inventory of experiment inputs. No CAS reads or trial reservations."""

import time

from . import (
    adapter_data,
    adapter_trial,
    classifier_trial,
    lab_exposure,
    lab_lora,
    lab_pilots,
    lab_release,
)
from . import lab_registry as reg

TRACKS = ("A", "B", "C")


def track(d):
    if d.get("method") in ("linear", "rerank") and not isinstance(
        d.get("benchmark"), dict
    ):
        return None
    if classifier_trial.applies(d):
        return "A"
    if (
        d.get("method") == "rerank"
        and (d.get("benchmark") or {}).get("target") == "fusion_relevance"
    ):
        return "B"
    if d.get("method") == "lora" and d.get("format") in (
        "token-pairs-jsonl-v1",
        adapter_data.FORMAT,
    ):
        return "C"
    return None


def role(d, kind, now):
    # Preserve denials already established by lab_api, including revoked bases.
    if not (
        d["status"] == "READY"
        and d["evaluate"] is True
        and d["expires"] > now
        and d["consent"] is True
        and d["independent"] is True
        and d["restrictions"] == "local_only"
        and isinstance(d["lineage"], list)
        and d["lineage"]
        and isinstance(d["splits"], dict)
        and isinstance(d["purposes"], list)
        and d["rows"] > 0
    ):
        return None
    splits = d["splits"]
    if (
        d["train"] is True
        and "train" in d["purposes"]
        and "evaluate" in d["purposes"]
        and all(splits.get(k, 0) > 0 for k in ("train", "validation", "test"))
        and d["format"] != adapter_data.FORMAT
    ):
        return "development"
    if (
        d["purposes"] == ["evaluate"]
        and splits == {"train": 0, "validation": 0, "test": d["rows"]}
        and (kind != "C" or d["format"] == adapter_data.FORMAT)
    ):
        return "control"
    return None


def model_key(m):
    return (
        m.get("dataset"),
        m.get("dataset_version"),
        m.get("source"),
        m.get("architecture"),
    )


def key(d):
    return d["id"], d["version"], d["digest"], d["method"]


def summarize(e, ns, kind, datasets, models, now, active, adapters):
    minimum = adapter_trial.GATE["min_groups"] if kind == "C" else lab_pilots.MIN_GROUPS
    result = dict.fromkeys(
        (
            "development",
            "control",
            "excluded",
            "runtime_missing",
            "contracts",
            "overlap",
            "too_small",
            "pairs",
            "candidates",
            "active_mismatch",
            "registered",
            "recorded",
            "other_plans",
        ),
        0,
    )
    result["minimum"] = minimum
    development = {}
    controls = []
    incumbent = active.get({"A": "linear", "B": "rerank"}.get(kind))
    reference = None
    for d in datasets:
        try:
            slot = role(d, kind, now)
            if slot is not None:
                identity = key(d)
                hash(identity)
                if kind != "C":
                    contract = reg.Benchmark.model_validate(d["benchmark"])
                    origins = {d["digest"], d["source_sha256"], *d["lineage"]}
        except (KeyError, TypeError, ValueError):
            slot = None
        if slot is None:
            result["excluded"] += 1
            continue
        result[slot] += 1
        if kind == "C":
            # A control enters the registry only through an already bound plan.
            # Even identical bases and tokenizers never authorize reassignment.
            if slot == "development":
                development[identity] = None
                if not d.get("lora_ready"):
                    result["runtime_missing"] += 1
        elif slot == "development":
            development[identity] = (contract, origins, "serve" in d["purposes"])
            if (
                incumbent
                and model_key(incumbent) == identity
                and "serve" in d["purposes"]
            ):
                reference = contract, origins
        else:
            controls.append((contract, origins, d))
    confirmation = dict.fromkeys(
        ("reserved", "exposed", "clear", "unchecked", "exploratory_only"), 0
    )
    result["confirmation"] = confirmation
    if kind == "C":
        blocked = e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=?",
            (ns, adapter_data.UNCERTAIN),
        ).fetchone()
        confirmation["history"] = "BLOCKED" if blocked else "ON_REGISTRATION"
        for plan in adapters:
            result[
                {"READY": "registered", "RECORDED": "recorded"}.get(
                    plan.get("status"), "other_plans"
                )
            ] += 1
    else:
        history, dispositions = lab_exposure.inventory(
            e, ns, "linear" if kind == "A" else "rerank", [d for _, _, d in controls]
        )
        confirmation["history"] = history
        count_pairs(
            kind,
            result,
            development,
            list(zip(controls, dispositions, strict=True)),
            incumbent,
            reference,
        )
    for m in models:
        if (
            m.get("status") == "CANDIDATE"
            and m.get("deployment") == "OFFLINE"
            and m.get("format") == (lab_lora.FORMAT if kind == "C" else "linear-v1")
            and model_key(m) in development
        ):
            result["candidates"] += 1
    return result


def count_pairs(kind, result, development, controls, incumbent, reference):
    # The same control must also be suitable for the current model. A missing
    # development record (including pagination) cannot establish that match.
    for contract, origins, serving in development.values():
        for (other, sources, data), disposition in controls:
            if contract != other:
                continue
            result["contracts"] += 1
            if not origins.isdisjoint(sources):
                result["overlap"] += 1
            elif incumbent and (
                not reference
                or reference[0] != other
                or not reference[1].isdisjoint(sources)
            ):
                result["active_mismatch"] += 1
            # At least one positive and one negative per numeric ranking group.
            elif data["rows"] < result["minimum"] * (2 if kind == "B" else 1):
                result["too_small"] += 1
            else:
                result["pairs"] += 1
                result["confirmation"][disposition] += 1
                if kind == "B" and not serving:
                    result["confirmation"]["exploratory_only"] += 1


def view(e, pid, ns, datasets, models, *, active=None, adapters=()):
    """Describe only the bounded lists displayed in this project snapshot."""
    with lab_release.snapshot(e):
        return _inventory(e, pid, ns, datasets, models, active, adapters)


def _inventory(e, pid, ns, datasets, models, active, adapters):
    now = time.time()
    buckets = {kind: [] for kind in TRACKS}
    for d in datasets:
        if d.get("project") == pid and (kind := track(d)):
            buckets[kind].append(d)
    # Registry projections have a page limit. Distinguish actually omitted
    # entries from a full last page, without iterating through the whole registry.
    partial = any(
        e.db.execute(
            "SELECT 1 FROM lab_objects WHERE scope=? AND kind=? LIMIT 1 OFFSET ?",
            (ns, name, len(rows)),
        ).fetchone()
        is not None
        for name, rows in (
            ("dataset", datasets),
            ("model", models),
            (adapter_trial.KIND, adapters),
        )
    )
    return {
        "version": 1,
        "partial": partial,
        "observed_at": now,
        "tracks": {
            kind: summarize(e, ns, kind, rows, models, now, active or {}, adapters)
            for kind, rows in buckets.items()
        },
    }
