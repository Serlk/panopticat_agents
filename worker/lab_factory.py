"""Reviewed declarative project extensions. No generated Python or shell execution."""

import argparse
import asyncio
import json
import sys
import time
from typing import Annotated, Literal

from pydantic import Field

from . import lab_metrics, lab_plugins, routing, trees
from . import lab_registry as reg
from .policy import SENSITIVE_PATTERN, Strict, require
from .profiles import Category

Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{1,39}$")]
Check = Literal[
    "verify-revision",
    "inspect-dependencies",
    "check-units",
    "check-tests",
    "report-limitations",
]
Agent = Literal["codex", "kimi", "strata"]
Op = Literal["count", "unique", "sum", "min", "max"]


class Input(Strict):
    values: list[Annotated[int, Field(ge=-(10**9), le=10**9)]] = Field(
        min_length=1, max_length=512
    )


class Output(Strict):
    result: dict[Op, int]


class Example(Strict):
    sample: Input
    expected: Output


class Recipe(Strict):
    schema_version: Literal[1]
    name: Name
    version: reg.Version
    project: reg.ID
    agent: Agent
    category: Category
    kind: Literal["skill", "tool"]
    rationale: str = Field(min_length=12, max_length=300, pattern=r"^[^\x00-\x1f]+$")
    checks: list[Check] = Field(default_factory=list, max_length=5)
    operations: list[Op] = Field(default_factory=list, max_length=5)
    examples: list[Example] = Field(default_factory=list, max_length=12)


def compute(spec, x):
    functions = {
        "count": len,
        "unique": lambda v: len(set(v)),
        "sum": sum,
        "min": min,
        "max": max,
    }
    return Output(result={op: functions[op](x.values) for op in spec.operations})


class RecipeRegression(ValueError):
    """The descriptor failed its own embedded examples."""


def parse(data):
    require(len(data) <= 16384, "descriptor too large")
    raw = json.loads(data, object_pairs_hook=reg.unique)
    require(
        isinstance(raw, dict) and type(raw.get("schema_version")) is int,
        "schema version required",
    )
    if raw["schema_version"] == 2:
        model = (
            lab_plugins.Evaluator
            if raw.get("kind") == "evaluation"
            else lab_plugins.Dashboard
        )
        spec = model.model_validate(raw)
        lab_plugins.contract(spec)
    else:
        spec = Recipe.model_validate(raw)
    require(not SENSITIVE_PATTERN.search(spec.rationale.encode()), "unsafe rationale")
    if spec.kind == "tool":
        require(
            not spec.checks
            and 0 < len(spec.operations) == len(set(spec.operations))
            and len({tuple(case.sample.values) for case in spec.examples}) >= 2,
            "distinct regression examples required",
        )
        for case in spec.examples:
            if compute(spec, case.sample) != case.expected:
                raise RecipeRegression("regression")
    elif spec.kind == "skill":
        require(
            not spec.examples
            and not spec.operations
            and 0 < len(spec.checks) == len(set(spec.checks)),
            "invalid checklist",
        )
    return spec


def evidence(e, pid, task_id):
    t = e.get(task_id)
    policy = e.project(pid)
    require(
        t["project"] == pid
        and t["task_id"] == task_id
        and t["root"] == str(policy.root)
        and t["kind"] == "task"
        and lab_metrics.verified_integration(t)
        and t["tests"][-1]["command"] == policy.test
        and policy.test
        and t.get("approved_policy") == routing.gate(e, t),
        "current independent review and tests required",
    )
    return t


def binding(e, pid, t):
    from .admin import identity

    policy = e.project(pid)
    require(
        t.get("history_binding") == identity(policy.root)
        and t.get("history_policy") == trees.digest(sorted(policy.exclude))
        and not t.get("cleaned"),
        "reviewed repository changed",
    )


def stage(e, pid, task_id, name):
    ns = reg.scope(e, pid)
    with e.transaction():
        t = evidence(e, pid, task_id)
        binding(e, pid, t)
        before, after = e.data(e.task(task_id))
        path = f"panopticat/extensions/{name}.json"
        trees.pathcheck(path, e.project(pid).exclude)
        require(
            path in after
            and after[path][0] == "100644"
            and before.get(path) != after[path],
            "reviewed descriptor required",
        )
        data = trees.raw(after[path])
        spec = parse(data)
        require(spec.name == name and spec.project == pid, "wrong scope")
        digest = reg.put(e.root, ns, data)
        row = {
            "id": name,
            "version": spec.version,
            "project": pid,
            "digest": digest,
            "task": task_id,
            "result": t["result_revision"],
            "commit": t["commit"],
            "kind": spec.kind,
            "agent": spec.agent,
            "category": spec.category,
            "status": "SHADOW",
            "calls": 0,
            "elapsed_ns": 0,
        }
        if spec.schema_version == 2:
            row["contract"] = lab_plugins.contract(spec)
        reg.register(e, pid, ns, "extension", row)
        return row


def verify(e, ns, row):
    task = evidence(e, row["project"], row["task"])
    require(
        task["result_revision"] == row["result"] and task["commit"] == row["commit"],
        "source changed",
    )
    spec = parse(reg.read(e.root, ns, row["digest"]))
    require(
        spec.name == row["id"]
        and all(
            getattr(spec, k) == row[k]
            for k in ("project", "version", "kind", "category", "agent")
        ),
        "descriptor mismatch",
    )
    if spec.schema_version == 2:
        binding(e, spec.project, task)
        require(
            reg.scope(e, spec.project) == ns
            and row.get("contract") == lab_plugins.contract(spec),
            "contract changed",
        )
    return spec


def save(e, ns, row, notify=True):
    e.db.execute(
        "UPDATE lab_objects SET body=? WHERE kind='extension' AND scope=? AND id=? AND version=?",
        (reg.encode(row).decode(), ns, row["id"], row["version"]),
    )
    if notify:
        reg.event(e, row["project"], ns, "extension", row)


def decide(e, pid, name, version, digest, action):
    ns = reg.scope(e, pid)
    with e.transaction():
        row = reg.fetch(e, ns, "extension", name, version)
        require(row["digest"] == digest, "digest changed")
        if action == "activate":
            require(
                row["status"] == "SHADOW" and row["calls"] > 0, "shadow check required"
            )
            spec = verify(e, ns, row)
            if spec.kind == "dashboard":
                count = e.db.execute(
                    """SELECT count(*) FROM lab_objects WHERE scope=? AND kind='extension'
                        AND id<>? AND json_extract(body,'$.kind')='dashboard'
                        AND json_extract(body,'$.status')='ACTIVE'""",
                    (ns, name),
                ).fetchone()[0]
                require(count < lab_plugins.MAX_CARDS, "active module limit")
            old = e.db.execute(
                """SELECT body FROM lab_objects WHERE scope=? AND kind='extension'
                AND id=? AND json_extract(body,'$.status')='ACTIVE'""",
                (ns, name),
            ).fetchone()
            if old:
                previous = json.loads(old[0])
                require(
                    previous["version"] < version
                    and all(
                        previous[k] == row[k] for k in ("kind", "agent", "category")
                    ),
                    "incompatible upgrade",
                )
                previous["status"] = "RETIRED"
                row["previous"] = previous["version"]
                save(e, ns, previous)
            row["status"] = "ACTIVE"
        elif action in {"disable", "rollback"} and row["status"] == "ACTIVE":
            if action == "rollback":
                require(row.get("previous"), "no previous version")
                previous = reg.fetch(e, ns, "extension", name, row["previous"])
                require(previous["status"] == "RETIRED", "invalid predecessor")
                verify(e, ns, previous)
                previous["status"] = "ACTIVE"
                save(e, ns, previous)
            row["status"] = "RETIRED"
        else:
            raise ValueError("invalid transition")
        save(e, ns, row)
        return row


def use(e, pid, name, version, agent, category, sample=None, *, shadow=False):
    ns = reg.scope(e, pid)
    with e.transaction():
        row = reg.fetch(e, ns, "extension", name, version)
        require(
            row["status"] == ("SHADOW" if shadow else "ACTIVE")
            and row["agent"] == agent
            and row["category"] == category,
            "inactive or outside scope",
        )
        spec = verify(e, ns, row)
        start = time.perf_counter_ns()
        if spec.kind == "tool":
            result = compute(spec, Input.model_validate(sample)).model_dump()
        elif spec.kind == "dashboard":
            require(sample is None, "dashboard takes no input")
            result = {"metrics": lab_plugins.preview(e, pid, ns, spec)}
        else:
            require(spec.kind == "skill" and sample is None, "expected checklist")
            result = {"checks": spec.checks}
        elapsed = time.perf_counter_ns() - start
        row["calls"] += 1
        row["elapsed_ns"] += elapsed
        save(e, ns, row, False)
        return {
            "result": result,
            "version": version,
            "digest": row["digest"],
            "shadow": shadow,
            "elapsed_ns": elapsed,
        }


def main():
    from .engine import Engine
    from .policy import load

    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument(
        "action",
        choices=["stage", "shadow", "activate", "use", "disable", "rollback", "list"],
    )
    parser.add_argument("name", nargs="?")
    parser.add_argument("--version", type=int)
    parser.add_argument("--task")
    parser.add_argument("--agent")
    parser.add_argument("--category")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--numeric", action="store_true")
    inputs.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    if (args.numeric or args.evaluation) and args.action not in {"shadow", "use"}:
        parser.error("input only allowed for shadow and use")
    e = Engine(load())
    pid = args.project
    try:
        e.project(pid)
        ns = reg.scope(e, pid)
        if args.action == "list":
            out = reg.entries(e, ns, "extension")
        elif args.action == "stage":
            out = stage(e, pid, args.task, args.name)
        elif args.evaluation:
            from . import lab_evaluation

            raw = sys.stdin.buffer.read(lab_evaluation.MAX_INPUT + 1)
            out = asyncio.run(
                lab_evaluation.run(
                    e,
                    pid,
                    args.name,
                    args.version,
                    args.agent,
                    args.category,
                    raw,
                    shadow=args.action == "shadow",
                    reload_policy=load,
                )
            )
        elif args.action in {"shadow", "use"}:
            values = None
            if args.numeric:
                buf = sys.stdin.buffer.read(16385)
                require(len(buf) <= 16384, "too large")
                values = json.loads(buf, object_pairs_hook=reg.unique)
            out = use(
                e,
                pid,
                args.name,
                args.version,
                args.agent,
                args.category,
                values,
                shadow=args.action == "shadow",
            )
        else:
            require(sys.stdin.isatty(), "owner terminal required")
            out = decide(
                e,
                pid,
                args.name,
                args.version,
                input("Confirm exact descriptor digest: "),
                args.action,
            )
        print(json.dumps(out))
    except lab_plugins.DENIALS:
        parser.error("extension operation denied")


if __name__ == "__main__":
    main()
