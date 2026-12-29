"""Private, paired holdout replay using the same two pure rules as the service."""

import hashlib
import inspect
import json
import linecache
import math
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from . import lab_cpu, routing
from . import lab_fusion as memory
from . import lab_rank_driver as lab_metrics
from . import lab_registry as reg
from .policy import require

KINDS = ("task", "plan", "analyze", "research")
MIN_GROUPS = 30


def validate(contract, method, rows):
    require(
        (method == "rerank") == (contract.target == "fusion_relevance"), "wrong task"
    )
    modes = {}
    for _, group, x, _ in rows:
        if method == "linear":
            require(
                len(x) >= 4 and set(x[:4]) <= {0, 1} and sum(x[:4]) == 1, "missing kind"
            )
            continue
        require(len(x) >= 7, "missing search signals")
        question, semantic, hit, lexical, vector, similarity, suggestion = x[:7]
        require(
            {question, semantic, hit, vector, suggestion} <= {0, 1}
            and modes.setdefault(group, x[:2]) == x[:2]
            and (hit or lexical == 0)
            and (vector or similarity == 0)
            and -1.000201 <= similarity <= 1.000201
            and (not vector or semantic)
            and (not suggestion or similarity >= 0.35)
            and (hit or similarity >= 0.35),
            "invalid or excluded search candidate",
        )


def _files(codes):
    # Trusted local scoring modules only. Re-read bytes on every check:
    # replacement may preserve file size, mtime and even the inode.
    return tuple(
        hashlib.sha256(Path(path).read_bytes()).digest()
        for path in dict.fromkeys(code.co_filename for code in codes)
    )


@lru_cache(maxsize=4)
def _definitions(functions, codes):
    initial = _files(codes)
    # inspect otherwise trusts cached file length and mtime, even on a
    # fresh definitions lookup after eviction.
    for path in {code.co_filename for code in codes}:
        linecache.cache.pop(path, None)
    definitions = tuple(inspect.getsource(fn) for fn in functions)
    return initial, definitions


def scoring_sources(functions):
    """Reuse only parsing of installed Python definitions, never release decisions."""
    codes = tuple(fn.__code__ for fn in functions)
    initial, definitions = _definitions(functions, codes)
    require(initial == _files(codes), "scoring sources changed; restart required")
    return definitions


def stamp():
    # Bind evidence to executable scoring rules as well as immutable input digests.
    return reg.sha(
        reg.encode(
            [
                KINDS,
                MIN_GROUPS,
                *scoring_sources(
                    (
                        routing.default_category,
                        memory.fusion_rank,
                        memory.contribution,
                        lab_cpu.prob,
                        lab_cpu.score,
                        lab_metrics.ranking_metrics,
                        validate,
                        classify,
                        rerank,
                        compare,
                        holdout,
                    )
                ),
            ]
        )
    )


def classify(rows, target, w):
    if w is not None:
        return lab_cpu.score(w, rows, "linear")
    tp = tn = fp = fn = 0
    for _, _, x, y in rows:
        predicted = routing.default_category(KINDS[x[:4].index(1)]) == target
        tp += int(predicted and y)
        fp += int(predicted and not y)
        tn += int(not predicted and not y)
        fn += int(not predicted and y)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(rows),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def rerank(groups, weights):
    metrics = [[] for _ in weights]
    for items in groups.values():
        hits = {i: x[3] for i, (x, _) in enumerate(items) if x[2]}
        scores = {i: x[5] for i, (x, _) in enumerate(items) if x[4]}
        flags = [{"suggestion": True} if x[6] else {} for x, _ in items]
        question, semantic = items[0][0][:2]
        order = memory.fusion_rank(
            flags, hits, scores, bool(question), "NPU" if semantic else "TEXT"
        )
        require(len(order) == len(items), "candidate mismatch")
        judgments = {str(i): y for i, (_, y) in enumerate(items)}
        for metrics_for_arm, w in zip(metrics, weights, strict=True):
            # Stable ties preserve the actual production ranking, never label order.
            permutation = (
                order
                if w is None
                else sorted(order, key=lambda i: -lab_cpu.prob(w, items[i][0]))
            )
            metrics_for_arm.append(
                lab_metrics.ranking_metrics(judgments, [str(i) for i in permutation], 5)
            )
    return [
        {k.replace("_at_k", "_at_5"): mean(row[k] for row in arm) for k in arm[0]}
        for arm in metrics
    ]


def compare(rows, method, target, weights, previous):
    start = time.perf_counter_ns()
    groups = defaultdict(list)
    for _, group, x, y in rows:
        groups[group].append((x, y))
    arms = [None, weights]
    if previous is not None:
        arms.append(previous)
    if method == "linear":
        results = [classify(rows, target, w) for w in arms]
        metric = "f1"
        name = "category_by_kind"
    else:
        results = rerank(groups, arms)
        metric = "ndcg_at_5"
        name = "search_fusion"
    duration = (time.perf_counter_ns() - start) / 1e6
    base, candidate = results[:2]
    incumbent = results[2] if previous is not None else None
    status, reason = "PASSED", "passed"
    if len(groups) < MIN_GROUPS or {r[-1] for r in rows} != {0, 1}:
        status, reason = "INCONCLUSIVE", "insufficient_groups"
    elif (
        candidate[metric] <= base[metric]
        or (
            method == "linear"
            and (
                candidate["loss"] > math.log(2)
                or candidate["accuracy"] < base["accuracy"]
            )
        )
        or (
            method == "rerank"
            and any(candidate[k] < base[k] for k in ("recall_at_5", "mrr"))
        )
    ):
        status, reason = "NOT_IMPROVED", "baseline_not_beaten"
    elif incumbent is not None:
        if method == "linear":
            wins = (
                candidate[metric] >= incumbent[metric]
                and candidate["accuracy"] >= incumbent["accuracy"]
                and candidate["loss"] <= incumbent["loss"]
                and (
                    candidate[metric] > incumbent[metric]
                    or candidate["loss"] < incumbent["loss"]
                )
            )
        else:
            wins = candidate[metric] > incumbent[metric] and all(
                candidate[k] >= incumbent[k] for k in ("recall_at_5", "mrr")
            )
        if not wins:
            status, reason = "NOT_IMPROVED", "incumbent_not_beaten"
    return {
        "method": method,
        "target": target,
        "metric": metric,
        "baseline_name": name,
        "baseline": base,
        "candidate": candidate,
        "incumbent": incumbent,
        "samples": len(rows),
        "groups": len(groups),
        "status": status,
        "reason": reason,
        "elapsed_ms": duration,
    }


def holdout(e, ns, model, train, test, weights):
    require(
        test["evaluate"]
        and test["purposes"] == ["evaluate"]
        and test["method"] == model["architecture"]
        and test["splits"]["test"] == test["rows"]
        and train.get("benchmark")
        and train["benchmark"] == test.get("benchmark")
        and not set(train["lineage"] + [train["source_sha256"]]).intersection(
            test["lineage"] + [test["source_sha256"]]
        ),
        "independent matching benchmark required",
    )
    rows = json.loads(reg.read(e.root, ns, test["digest"]))
    used = json.loads(reg.read(e.root, ns, train["digest"]))
    features = {tuple(round(x * 1e6) for x in row[2]) for row in used}
    groups = {row[1] for row in used}
    require(
        all(
            s == "test"
            and g not in groups
            and len(x) == len(weights) - 1
            and tuple(round(v * 1e6) for v in x) not in features
            for s, g, x, _ in rows
        ),
        "holdout overlap or dimension mismatch",
    )
    validate(reg.Benchmark.model_validate(test["benchmark"]), test["method"], rows)
    return rows


def slot(model):
    return model.get("evaluation", {}).get("slot", model["architecture"])


def same_active(model, active):
    check = model["evaluation"]
    return (check.get("active_id"), check.get("active_digest")) == (
        (active["id"], active["digest"]) if active else (None, None)
    )


PUBLIC_FIELDS = (
    "model",
    "method",
    "target",
    "dataset",
    "version",
    "status",
    "samples",
    "groups",
    "metric",
    "baseline_name",
    "baseline",
    "candidate",
    "incumbent",
    "active_id",
    "elapsed_ms",
    "created",
    "reason",
    "id",
    "digest",
)


def public(e, ns, active):
    items = []
    for row in e.db.execute(
        """SELECT body FROM lab_objects WHERE scope=? AND kind='comparison'
                            ORDER BY json_extract(body,'$.created') DESC LIMIT 50""",
        (ns,),
    ):
        obj = json.loads(row[0])
        record = obj["report"] | {"id": obj["id"], "digest": obj["digest"]}
        test = reg.permissions(
            reg.fetch(e, ns, "dataset", record["dataset"], record["version"])
        )
        train = reg.permissions(
            reg.fetch(e, ns, "dataset", record["training"], record["training_version"])
        )
        model = reg.fetch(e, ns, "model", record["model"], 1)
        if (
            model["status"] in {"VALIDATED", "SHADOW", "APPROVED"}
            and model.get("evaluation", {}).get("comparison") == obj["id"]
            and not same_active(model, active.get(slot(model)))
        ):
            record.update(status="BLOCKED", reason="active_changed")
        permitted = test["evaluate"] and train["evaluate"] and train["train"]
        valid = reg.sha(reg.encode(obj["report"])) == obj["digest"]
        if valid and permitted and "trial" in record:
            from . import classifier_trial

            try:
                classifier_trial.verify(e, ns, obj)
                valid = reg.read(e.root, ns, obj["digest"]) == reg.encode(obj["report"])
            except (
                ValueError,
                TypeError,
                OSError,
                KeyError,
                IndexError,
                RecursionError,
            ):
                valid = False
            if valid:
                try:
                    classifier_trial.check_expiry(e, ns, record)
                except (ValueError, TypeError, KeyError, IndexError):
                    permitted = False
        if not valid or not permitted:
            record.update(
                status="BLOCKED",
                reason="invalid_report" if not valid else "permission_withdrawn",
                candidate={},
                baseline={},
                incumbent=None,
            )
        items.append({key: record[key] for key in PUBLIC_FIELDS})
    return items
