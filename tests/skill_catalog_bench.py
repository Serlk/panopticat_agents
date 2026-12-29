"""Reproducible CPU-only shortlist stress test. No files, project state or device."""

import json
import math
import statistics
import time

from worker import profiles, semantic, skill_graph


def evaluate(size, constrained):
    names = [f"module{i:03d}" for i in range(size)]
    target = names[-1]
    mandatory = names[:-1] if constrained else []
    policy = profiles.SkillPolicy()
    # Synthetic metadata only. In this isolated ranking test all entries cost
    # the same and all descriptions have identical document frequency.
    index = skill_graph.Catalog(
        policy,
        {
            name: skill_graph.Entry("shared", "0" * 64, 96, "geometry review")
            for name in names
        },
        dict.fromkeys(names, "shared"),
    )
    fixed = index.bundle("testing", mandatory, "codex")
    if fixed.missing or fixed.blocked:
        raise ValueError("invalid test bundle")
    req = semantic.Inspect(
        action="skills", query="geometry", category="testing", limit=1
    )
    rows = [
        {"skill": name, "scope": "shared", "text": name + " geometry review"}
        for name in names
    ]

    def run(order, full):
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        catalog = semantic.Lexicon(order, full=full)
        pool, lex = catalog.shortlist(req.query)
        selected, _ = semantic.rank(
            req,
            pool if full else pool[:24],
            lex,
            {},
            {},
            fixed,
            index,
            catalog=catalog if full else None,
        )
        return (
            selected[0]["name"] if selected else None,
            time.perf_counter_ns() - wall,
            time.thread_time_ns() - cpu,
        )

    groups = {"legacy": [], "catalog": []}
    for full in (False, True):
        run(rows, full)
    for i in range(size):
        order = rows[i:] + rows[:i]
        for full in (True, False) if i % 2 else (False, True):
            groups["catalog" if full else "legacy"].append(run(order, full))

    results = {}
    for mode, samples in groups.items():
        selected, wall, cpu = zip(*samples, strict=True)
        results[mode] = {
            "different_outputs": len(set(selected)),
            "target_chosen": selected.count(target) if constrained else None,
            "wall_us_p50": round(statistics.median(wall) / 1000, 1),
            "wall_us_p95": round(sorted(wall)[math.ceil(size * 0.95) - 1] / 1000, 1),
            "thread_us_p50": round(statistics.median(cpu) / 1000, 1),
        }
    return {
        "size": size,
        "mandatory": len(mandatory),
        "rotations": size,
        "modes": results,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "synthetic": True,
                "ranking_only": True,
                "cases": [evaluate(n, b) for n in (24, 48, 256) for b in (True, False)],
            },
            indent=2,
        )
    )
