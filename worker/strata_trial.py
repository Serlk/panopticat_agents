"""Owner-only, blinded replay of Strata navigation selection. No inference or writes."""

import argparse
import json
import re
import shlex
import time
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field, model_validator

from . import (
    atlas,
    briefing,
    memory,
    profiles,
    strata_access,
    structure,
    supervision,
    trees,
)
from . import lab_metrics as metrics
from . import lab_registry as reg
from .policy import Strict, require

PROTOCOL = "strata-navigation-v1"
ARMS = ("pool_text", "linked_text", "cold_text")
K = briefing.WORKER_REFERENCES
BUDGET = briefing.STRATA_BYTES - briefing.NAVIGATION_OVERHEAD
Source = Annotated[str, Field(min_length=1, max_length=220)]


class Question(Strict):
    id: reg.ID
    query: str = Field(min_length=1, max_length=320)


class Sample(Strict):
    protocol: Literal["strata-navigation-v1"]
    project: reg.ID
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    paths: list[Source] = Field(min_length=1, max_length=16)
    cases: list[Question] = Field(min_length=30, max_length=50)

    @model_validator(mode="after")
    def distinct(self):
        require(len(set(self.paths)) == len(self.paths), "duplicate path")
        queries = {" ".join(c.query.casefold().split()) for c in self.cases}
        require(
            len({c.id for c in self.cases}) == len(queries) == len(self.cases)
            and all(memory.safe(c.query) and c.query.strip() for c in self.cases),
            "invalid questions",
        )
        return self


class Anchor(Strict):
    path: Source
    line: int = Field(ge=1)
    grade: int = Field(ge=1, le=5)


class Judgment(Strict):
    no_answer: bool
    relevant: list[Anchor] = Field(max_length=K)


class Control(Strict):
    plan: reg.Digest
    provenance: metrics.Provenance
    independent_cases: bool = False
    judgments: dict[reg.ID, Judgment] = Field(min_length=30, max_length=50)


def identity(row):
    return reg.sha(reg.encode([row["path"], row["line"]]))[:48]


def select(rows, query, arm):
    """Same ranked pool and packing cost. Only reserve slots for unambiguous names."""
    require(arm in ARMS, "unknown strategy")
    pool = [r.copy() for r in rows]
    hits = briefing.rank(pool, query)
    current = briefing.pack(hits, K, BUDGET)
    if arm != "linked_text":
        return current

    identifiers = set(re.findall(r"\b[A-Za-z_]\w{1,79}\b", query))
    definitions = [
        r for r in pool if r["kind"] == "code" and r["symbol"] in identifiers
    ]
    if len(definitions) != 1:
        return current
    seed = definitions[0]
    symbol = seed["symbol"]
    # Imports and calls share the parser's refs. Never assert a resolved call edge.
    refs = [
        r
        for r in pool
        if r["kind"] in {"code", "test"} and symbol in r["refs"] and r is not seed
    ]
    refs.sort(
        key=lambda r: (
            -r.get("score", 0),
            r["end_line"] - r["line"],
            r["path"],
            r["line"],
        )
    )
    prefix = [seed]
    for kind in ("code", "test"):
        if ref := next((r for r in refs if r["kind"] == kind), None):
            prefix.append(ref)

    chosen = []
    for row in [briefing.projection(r, "context") for r in prefix] + current:
        if (
            row not in chosen
            and len(briefing.encode([*chosen, row]).encode()) <= BUDGET
        ):
            chosen.append(row)
        if len(chosen) == K:
            break
    return chosen


def binding(e, sample):
    e.assert_current()
    atlas.check_policy(e)
    pid = sample.project
    require(not supervision.local_policy(e, pid), "project policy")
    root = e.read_project(pid, shared=False)
    version, profile = profiles.stored(e, pid)
    require(profile.lifecycle_stage not in {"PAUSED", "ARCHIVED"}, "inactive project")
    return root, version, reg.sha(reg.encode(profile.model_dump(mode="json")))


def scope(e, sample):
    current = binding(e, sample)
    require(
        strata_access.revision(current[0])[0] == sample.revision, "revision changed"
    )
    return current


def is_game(sample, root):
    return sample.project == "vehicledemo" or root.root.name.casefold() == "vehicledemo"


def snapshot(e, sample, root, *, line_counts=None):
    game = is_game(sample, root)
    for path in sample.paths:
        trees.pathcheck(path, root.exclude)
        require(
            structure.suitable(path, root.exclude, game)
            and PurePosixPath(path).suffix.lower() not in structure.ASSET,
            "ineligible path",
        )
    index = strata_access.index(root, sample.revision, sample.paths)
    require(index.keys() == set(sample.paths), "incomplete snapshot")
    blobs = {}
    remaining = min(e.cfg.bound, atlas.PAGE_BYTES)
    for path in sorted(index):
        files, _ = strata_access.materialize(
            root, index, "head -c 4096 -- " + shlex.quote(path), remaining
        )
        blob = trees.raw(files[path])
        require(len(blob) <= atlas.MAX_FILE, "oversize blob")
        blobs[path] = blob
        remaining -= len(blob)
    if line_counts is not None:
        line_counts.update(
            {path: len(blob.decode().splitlines()) for path, blob in blobs.items()}
        )
    units = atlas.compile_page(blobs)
    require(units.keys() == index.keys(), "unsupported file")
    rows = [r for group in units.values() for r in group if memory.safe(r["text"])]
    require(0 < len(rows) <= briefing.MAX_CANDIDATES, "candidate limit")
    return rows, index


def replay(e, sample):
    """The selector sees only the questions and the permitted pre-fix snapshot."""
    before = scope(e, sample)
    implementation = reg.service_digest()
    started = time.monotonic_ns()
    rows, index = snapshot(e, sample, before[0])
    setup_ms = (time.monotonic_ns() - started) / 1e6
    by_file = {path: [r for r in rows if r["path"] == path] for path in index}
    runs = {}
    receipts = {}
    for i, case in enumerate(sample.cases):
        runs[case.id] = {}
        receipts[case.id] = {}
        offset = i % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            start = time.perf_counter_ns()
            cpu = time.thread_time_ns()
            pool = rows
            if arm == "cold_text":
                order = briefing.inspection_paths(
                    index,
                    before[0],
                    is_game(sample, before[0]),
                    case.query,
                    {},
                    read_index=True,
                )
                pool = [row for name in order for row in by_file[name]]
            entries = select(pool, case.query, arm)
            packed = briefing.encode(entries).encode()
            cpu_ms = (time.thread_time_ns() - cpu) / 1e6
            latency_ms = (time.perf_counter_ns() - start) / 1e6
            require(len(packed) <= BUDGET and len(entries) <= K, "budget exceeded")
            receipts[case.id][arm] = reg.sha(packed)
            runs[case.id][arm] = metrics.Ranking(
                ids=[identity(r) for r in entries],
                context_bytes=len(packed) if entries else 0,
                latency_ms=latency_ms,
                cpu_ms=cpu_ms,
            )
    require(before == scope(e, sample), "scope changed")
    require(implementation == reg.service_digest(), "source changed")
    digest = reg.sha(reg.encode(sample.model_dump()))
    plan = reg.sha(
        reg.encode(
            [
                PROTOCOL,
                digest,
                before[0].pin,
                before[0].exclude,
                before[1:],
                index,
                K,
                BUDGET,
                atlas.VERSION,
                implementation,
                receipts,
            ]
        )
    )
    header = {
        "protocol": PROTOCOL,
        "plan": plan,
        "sample_sha256": digest,
        "worker_sha256": implementation,
        "cases": len(runs),
        "snapshot_ms": setup_ms,
        "k": K,
        "navigation_bytes": BUDGET,
        "model_calls": 0,
    }
    return header, runs, {identity(r) for r in rows}


def assess(header, runs, available, control):
    require(
        control.plan == header["plan"]
        and control.provenance.source_sha256 == header["sample_sha256"]
        and control.judgments.keys() == runs.keys(),
        "control mismatch",
    )
    pairs, negatives = [], []
    for key, result in runs.items():
        labels = control.judgments[key]
        relevance = {identity(a.model_dump()): a.grade for a in labels.relevant}
        require(
            len(relevance) == len(labels.relevant)
            and relevance.keys() <= available
            and labels.no_answer == (not relevance),
            "invalid judgment",
        )
        if labels.no_answer:
            negatives.append(result)
            continue
        pairs.append(
            metrics.EvaluationCase(
                id=key,
                relevance=relevance,
                baseline=result[ARMS[0]],
                candidate=result[ARMS[1]],
            )
        )
    require(len(pairs) >= metrics.MIN_OUTCOMES, "not enough positive cases")

    def strategy(arm):
        return metrics.Strategy(
            id=arm, config_sha256=reg.sha(reg.encode([control.plan, arm]))
        )

    report = metrics.compare_rankings(pairs, strategy(ARMS[0]), strategy(ARMS[1]), K)
    limited = [
        pair.model_copy(
            update={"baseline": runs[pair.id]["cold_text"], "candidate": pair.baseline}
        )
        for pair in pairs
    ]
    expanded = metrics.compare_rankings(
        limited, strategy("cold_text"), strategy("pool_text"), K
    )
    report["cold"] = expanded["baseline"]
    report["pool_expansion_delta"] = expanded["paired_delta"]
    for key, arm in zip(("baseline", "candidate", "cold"), ARMS, strict=True):
        full = sum(p.relevance.keys() <= set(runs[p.id][arm].ids) for p in pairs)
        report[key].update(
            all_anchors=full,
            all_anchors_wilson95=metrics.wilson(full, len(pairs))
            if control.independent_cases
            else None,
            negative_nonempty=sum(bool(r[arm].ids) for r in negatives),
            all_latency_ms=metrics.distribution(
                [r[arm].latency_ms for r in runs.values()]
            ),
        )
    return (
        header
        | report
        | {
            "positive_cases": len(pairs),
            "negative_cases": len(negatives),
            "control_sha256": reg.sha(reg.encode(control.model_dump())),
            "status": "OFFLINE_ONLY",
            "independence_attested": control.independent_cases,
        }
    )


def read(path, schema):
    raw = reg.regular(path, 256 * 1024)
    return schema.model_validate(json.loads(raw, object_pairs_hook=reg.unique))


def main(argv=None):
    from .engine import Engine
    from .policy import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, nargs="?")
    parser.add_argument("--schema", choices=("sample", "control"))
    parser.add_argument("--control", type=Path)
    parser.add_argument("--attest-independent-rights", action="store_true")
    args = parser.parse_args(argv)
    if args.schema:
        if args.sample or args.control:
            parser.error("Schema output does not take files")
        schema = Sample if args.schema == "sample" else Control
        print(json.dumps(schema.model_json_schema(), indent=2))
        return
    if not args.sample or not args.attest_independent_rights:
        parser.error("A sample and --attest-independent-rights are required")
    try:
        sample = read(args.sample, Sample)
        e = Engine(load(), existing=True)
        try:
            e.live_memory_config = True
            e.db.execute("PRAGMA query_only=ON")
            authorized = scope(e, sample)
            header, runs, available = replay(e, sample)
            report = header
            if args.control:
                report = assess(header, runs, available, read(args.control, Control))
            require(scope(e, sample) == authorized, "scope changed")
        finally:
            e.db.close()
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    except Exception:  # noqa: BLE001 - never echo paths, queries or labels
        parser.error(
            "Strata navigation replay refused. Check scope, inputs and revision."
        )


if __name__ == "__main__":
    main()
