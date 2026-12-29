"""Bounded local training and assessment costs. Read-only, never a release gate."""

from . import lab_lora
from . import lab_registry as reg
from .policy import require

ERRORS = (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError)


def number(value):
    # Invalid or absent counters never mean zero. Keep JSON safe for the client.
    return value if type(value) in (float, int) and 0 <= value < 2**53 else None


def ms(ns):
    value = number(ns)
    return value / 1e6 if value is not None else None


def training(run):
    rows = run["history"]
    require(len(rows) == run["epoch"] <= 30, "invalid epoch history")
    timings = run.get("epoch_timing", {})
    require(isinstance(timings, dict), "invalid telemetry")
    prep, calls, driver, peaks = [], [], [], []
    for i, row in enumerate(rows, 1):
        require(row["epoch"] == i, "unordered epoch history")
        elapsed = number(row.get("seconds"))
        peak = number(row.get("ram_mb"))
        if elapsed is not None:
            driver.append(elapsed * 1000)
        if peak is not None:
            peaks.append(peak)
        t = timings.get(str(i), {})
        if not isinstance(t, dict):
            continue
        a, b = ms(t.get("prep_ns")), ms(t.get("call_ns"))
        if a is not None and b is not None:
            prep.append(a)
            calls.append(b)
    return {
        "epochs": len(rows),
        "host_epochs": len(calls),
        "prep_ms": sum(prep) if prep else None,
        "call_ms": sum(calls) if calls else None,
        "driver_ms": sum(driver) if driver else None,
        "driver_epochs": len(driver),
        "peak_mib": max(peaks, default=None),
        "peak_epochs": len(peaks),
    }


def comparison(e, ns, run, model, item):
    """Charge each numeric report once, including all arms. Never add plan time."""
    row = reg.fetch(e, ns, "comparison", item["id"], 1)
    r = row["report"]
    test = reg.permissions(reg.fetch(e, ns, "dataset", r["dataset"], r["version"]))
    require(
        row["id"] == item["id"]
        and row["status"] == item["status"] == r["status"]
        and r["model"] == run["id"]
        and r["weights"] == model["digest"]
        and r["training"] == run["dataset"]
        and r["training_version"] == run["version"]
        and r["training_digest"] == run["digest"]
        and r["environment"] == run["environment"]
        and r.get("assessment_epoch") == model.get("assessment_epoch")
        and r["method"] == run["method"]
        and test["evaluate"]
        and r["test_digest"] == test["digest"]
        and row["digest"] == item["digest"] == reg.sha(reg.encode(r))
        and reg.regular(reg.path_for(e.root, ns, row["digest"], create=False), 65536)
        == reg.encode(r),
        "unbound comparison",
    )
    metric = r["metric"]
    require(metric in {"f1", "ndcg_at_5", "context_bytes"}, "unknown metric")
    return {
        "id": item["id"],
        "status": r["status"],
        "metric": metric,
        "baseline": number(r["baseline"][metric]),
        "candidate": number(r["candidate"][metric]),
        "groups": r["groups"],
        "elapsed_ms": number(r["elapsed_ms"]),
        "cpu_ms": number(r.get("cpu_ms")),
        "peak_bytes": number(r.get("process_peak_rss_bytes")),
        "sandbox_ms": None,
    }


def adapter(item):
    result = item["result"]
    m = result["measurements"]
    return {
        "id": item["id"],
        "status": result["outcome"],
        "metric": "exact",
        "baseline": m["baseline"]["exact"],
        "candidate": m["candidate"]["exact"],
        "groups": item["groups"],
        "samples": item["samples"],
        "elapsed_ms": ms(m["elapsed_ns"]),
        "cpu_ms": ms(m["cpu_ns"]),
        "peak_bytes": number(m["peak_bytes"]),
        "sandbox_ms": ms(result["sandbox_ns"]),
    }


def project(e, pid, ns, runs, comparisons, trials, adapters):
    """Project only the same scoped, limited windows the operator can inspect.
    Old immutable runs are never enriched in-place. No history joins by weight alone.
    """
    costs = {}
    for run in runs:
        key = run["id"]
        if run["scope"] != ns or run["project"] != pid:
            continue
        try:
            stats = training(run)
        except ERRORS:
            continue
        stats.update(import_ms=None, reports=[], unresolved=0)
        costs[key] = stats
        try:
            data = reg.allowed(e, run)
            if run["method"] in lab_lora.METHODS:
                lab_lora.binding(e, ns, data)
            stats["import_ms"] = ms(data.get("import_ns"))
            if run["status"] != "COMPLETED":
                continue
            model = reg.fetch(e, ns, "model", key, 1)
            require(
                model["id"] == key
                and model["dataset"] == run["dataset"]
                and model["dataset_version"] == run["version"]
                and model["architecture"] == run["method"]
                and model["environment"] == run["environment"]
                and model["source"] == run["digest"],
                "changed model",
            )
        except ERRORS:
            continue
        if run["method"] in lab_lora.METHODS:
            items = [
                item
                for item in adapters
                if item.get("model") == key and item.get("weights") == model["digest"]
            ]
            stats["reports"] = [
                adapter(item) for item in items if item["status"] == "RECORDED"
            ]
        else:
            items = [item for item in trials if item.get("model") == key]
            for item in comparisons:
                if item["model"] != key or item["status"] == "BLOCKED":
                    continue
                try:
                    stats["reports"].append(comparison(e, ns, run, model, item))
                except ERRORS:
                    continue
        stats["unresolved"] = sum(
            x["status"] in {"STARTED", "INTERRUPTED"} for x in items
        )
    return costs
