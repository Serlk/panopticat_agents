"""Owner-requested v1 contract comparison. No use, activation or model calls."""

import json
from itertools import product
from typing import Literal

from . import lab_factory as factory
from . import lab_registry as reg
from .policy import Strict, require

PROTOCOL = "recipe-contract-v1"


class Ref(Strict):
    version: reg.Version
    digest: reg.Digest


class Pair(Strict):
    action: Literal["compare_extensions"]
    name: factory.Name
    generation: reg.Digest
    baseline: Ref
    candidate: Ref


def listing(e, ns):
    rows = reg.entries(e, ns, "extension")
    # Only the final name in the sorted page can span the boundary. Include
    # at most one extra active version, never an unbounded history.
    if len(rows) == 100:
        name = rows[-1]["id"]
        group = [r for r in rows if r["id"] == name]
        if any(
            r["kind"] in ("tool", "skill") and r["status"] == "SHADOW" for r in group
        ) and not any(r["status"] == "ACTIVE" for r in group):
            other = e.db.execute(
                """SELECT body FROM lab_objects WHERE scope=? AND kind='extension'
                   AND id=? AND version<? AND json_extract(body,'$.status')='ACTIVE'
                   ORDER BY version DESC LIMIT 1""",
                (ns, name, rows[-1]["version"]),
            ).fetchone()
            if other:
                rows.append(json.loads(other[0]))
    return rows


def generation(e, ns):
    # The latest extension lifecycle change fences even an activation followed by rollback.
    seq = e.db.execute(
        "SELECT max(seq) FROM lab_history WHERE scope=? AND kind='extension'", (ns,)
    ).fetchone()[0]
    return reg.sha(reg.encode([PROTOCOL, ns, seq]))


def resolve(e, pid, ns, name, ref, expected):
    record = e.db.execute(
        """SELECT digest,body FROM lab_objects WHERE scope=? AND kind='extension'
        AND id=? AND version=?""",
        (ns, name, ref.version),
    ).fetchone()
    require(record and record[0] == ref.digest, "unknown descriptor")
    row = json.loads(record[1], object_pairs_hook=reg.unique)
    require(
        (row["project"], row["id"], row["version"], row["digest"], row["status"])
        == (pid, name, ref.version, ref.digest, expected)
        and row["kind"] in ("tool", "skill"),
        "incompatible descriptor",
    )
    factory.binding(e, pid, e.get(row["task"]))
    spec = factory.verify(e, ns, row)
    require(isinstance(spec, factory.Recipe), "expected recipe")
    return spec


def probes():
    # Exhaustive short ternary sequences plus boundary cases. Independent of
    # the self-tests and fixed before observing either descriptor.
    for n in range(1, 5):
        yield from product((-1, 0, 1), repeat=n)
    yield (-(10**9), 10**9, 0, -(10**9))
    yield (10**9,) * 512
    yield tuple(range(-256, 256))


def oracle(values):
    ordered = sorted(values)
    total = 0
    distinct = 0
    for i, x in enumerate(ordered):
        total += x
        distinct += int(not i or ordered[i - 1] != x)
    return {
        "count": len(ordered),
        "unique": distinct,
        "sum": total,
        "min": ordered[0],
        "max": ordered[-1],
    }


def evaluate(a, b):
    require(
        (a.name, a.project, a.kind, a.agent, a.category)
        == (b.name, b.project, b.kind, b.agent, b.category)
        and a.version < b.version,
        "incompatible upgrade",
    )
    skill = a.kind == "skill"
    left, right = (a.checks, b.checks) if skill else (a.operations, b.operations)
    removed = [k for k in left if k not in right]
    added = [k for k in right if k not in left]
    reordered = skill and [k for k in left if k in right] != [
        k for k in right if k in left
    ]
    report = {
        "baseline": left,
        "candidate": right,
        "removed": removed,
        "added": added,
        "reordered": reordered,
    }
    regression = bool(removed or reordered)
    if skill:
        report["output_bytes"] = [
            len(reg.encode({"checks": checks})) for checks in (left, right)
        ]
    else:
        samples = dict.fromkeys(probes())
        fixed = len(samples)
        samples.update(
            (tuple(case.sample.values), None)
            for spec in (a, b)
            for case in spec.examples
        )
        errors = [0, 0]
        sizes = [0, 0]
        changed = 0
        for values in samples:
            x = factory.Input(values=list(values))
            truth = oracle(values)
            results = []
            for i, spec in enumerate((a, b)):
                result = factory.compute(spec, x).result
                errors[i] += int(result != {key: truth[key] for key in spec.operations})
                sizes[i] += len(reg.encode({"result": result}))
                results.append(result)
            changed += int(results[0] != results[1])
        report.update(
            cases=len(samples),
            fixed_cases=fixed,
            failures=errors,
            changed_outputs=changed,
            output_bytes=sizes,
        )
        regression |= any(errors) or (not added and changed > 0)
    # Strict API consumers may reject additional keys. Never classify an
    # extension as safe to deploy solely from the absence of regressions.
    report["verdict"] = (
        "REGRESSION"
        if regression
        else "REVIEW_ADDITIONS"
        if added
        else "EQUIVALENT_CONTRACT"
    )
    return report


def compare(e, pid, op):
    with e.transaction():
        ns = reg.scope(e, pid)
        require(op.generation == generation(e, ns), "stale snapshot")
        arms = []
        failed = []
        for ref, status in ((op.baseline, "ACTIVE"), (op.candidate, "SHADOW")):
            try:
                arms.append(resolve(e, pid, ns, op.name, ref, status))
            except factory.RecipeRegression:
                failed.append(ref.version)
        if failed:
            require(reg.scope(e, pid) == ns, "scope changed")
            e.emit(
                "LAB_EXTENSION_SELF_TEST_FAILED",
                source="lab",
                project=pid,
                payload={"protocol": PROTOCOL, "versions": ",".join(map(str, failed))},
            )
            return {
                "project": pid,
                "protocol": PROTOCOL,
                "pair": op.model_dump(exclude={"action"}),
                "status": "SELF_TEST_FAILED",
                "versions": failed,
            }
        a, b = arms
        report = evaluate(a, b)
        require(reg.scope(e, pid) == ns, "scope changed")
        pair = op.model_dump(exclude={"action"})
        fingerprint = reg.sha(reg.encode([PROTOCOL, pair, report]))
        e.emit(
            "LAB_EXTENSION_COMPARED",
            source="lab",
            project=pid,
            payload={
                "protocol": PROTOCOL,
                "kind": a.kind,
                "baseline": a.version,
                "candidate": b.version,
                "verdict": report["verdict"],
                "fingerprint": fingerprint,
            },
        )
        return {
            "project": pid,
            "protocol": PROTOCOL,
            "kind": a.kind,
            "pair": pair,
            "report": report,
            "fingerprint": fingerprint,
        }
