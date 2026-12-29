"""One bounded epoch of binary logistic regression. Standalone offline process."""

import json
import math
import random
import resource
import sys
import time
from collections import defaultdict


def prob(w, x):
    return 1 / (1 + math.exp(-max(-30, min(30, w[-1] + math.sumprod(w[:-1], x)))))


def score(w, rows, method):
    groups = defaultdict(list)
    loss = correct = tp = fp = fn = brier = 0
    for _, g, x, y in rows:
        p = prob(w, x)
        loss -= math.log(p if y else 1 - p)
        brier += (p - y) ** 2
        correct += int((p >= 0.5) == y)
        tp += int(y and p >= 0.5)
        fp += int(not y and p >= 0.5)
        fn += int(y and p < 0.5)
        groups[g].append((p, y))
    n = len(rows)
    metrics = {
        "loss": loss / n,
        "accuracy": correct / n,
        "brier": brier / n,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": n - tp - fp - fn,
    }
    if method == "rerank":
        rr = recall = ndcg = 0
        for items in groups.values():
            total = sum(x[1] for x in items)
            if not 0 < total < len(items):
                raise ValueError("unjudged group")
            items.sort(key=lambda t: -t[0])
            ranks = [i + 1 for i, (_, y) in enumerate(items) if y]
            rr += 1 / ranks[0]
            recall += sum(i <= 5 for i in ranks) / total
            dcg = lambda r: sum(1 / math.log2(i + 1) for i in r if i <= 5)
            ndcg += dcg(ranks) / dcg(range(1, total + 1))
        metrics.update(
            mrr=rr / len(groups),
            recall_at_5=recall / len(groups),
            ndcg_at_5=ndcg / len(groups),
        )
    return metrics


def step(data):
    start = time.monotonic()
    rows = data["rows"]
    train, valid, test = (
        [r for r in rows if r[0] == s] for s in ("train", "validation", "test")
    )
    if len({r[-1] for r in train}) != 2:
        raise ValueError("needs both classes")
    epoch = data["epoch"]
    w = data["weights"] or [0.0] * (len(rows[0][2]) + 1)
    rng = random.Random(data["seed"] + epoch)
    rng.shuffle(train)
    rate = 0.1 / math.sqrt(epoch)
    for _, _, x, y in train:
        delta = rate * (prob(w, x) - y) / (1 + math.sumprod(x, x))
        for i, v in enumerate(x):
            w[i] -= delta * v
        w[-1] -= delta
    mode = data["method"]
    validation = score(w, valid, mode)["loss"]
    loss = score(w, train, mode)["loss"]
    improved = data["best_loss"] is None or validation < data["best_loss"] - 1e-8
    best = w[:] if improved else data["best"]
    stale = 0 if improved else data["stale"] + 1
    final = epoch == data["epochs"] or stale >= 4
    metrics = score(best, test, mode) if final else {}
    if final:
        # Fixed comparison only. A zero score preserves input order for ranking.
        metrics.update(
            {"baseline_" + k: v for k, v in score([0.0] * len(w), test, mode).items()}
        )
    return {
        "weights": w,
        "best": best,
        "best_loss": validation if improved else data["best_loss"],
        "stale": stale,
        "final": final,
        "metrics": metrics,
        "history": {
            "epoch": epoch,
            "loss": loss,
            "validation_loss": validation,
            "learning_rate": rate,
            "seconds": time.monotonic() - start,
            "ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        },
    }


if __name__ == "__main__":
    try:
        print(json.dumps(step(json.load(sys.stdin)), allow_nan=False))
    except MemoryError:
        sys.exit(71)
    except (ValueError, TypeError, KeyError, OverflowError):
        sys.exit(65)
