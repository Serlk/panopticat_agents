"""API 1. Reviewed declarations may select facts, never import or invoke code."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import Field, model_validator

from . import lab_registry as reg
from .policy import Strict, require
from .profiles import Category

API = 1
MAX_CARDS = 12
Key = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{1,39}$")]
Permission = Annotated[str, Field(pattern=r"^[a-z]+\.[a-z_]+$")]
Kind = Literal[
    "provider_adapter",
    "rag_backend",
    "model_runtime",
    "training_backend",
    "evaluation_backend",
    "artifact_handler",
    "project_profile",
    "hardware_monitor",
    "developer_tool",
    "dashboard_module",
]


@dataclass(frozen=True)
class Port:
    kind: Kind
    permission: str
    keys: tuple[str, ...]


# Host-owned vocabulary. Version 1 grants projection of counters only.
PORTS = (
    Port(
        "provider_adapter",
        "attempts.read",
        (
            "attempts",
            "failed_attempts",
            "failovers",
            "measured_attempts",
            "known_tokens",
        ),
    ),
    Port("rag_backend", "encoder.read", ("embedding_batch_limit",)),
    Port("model_runtime", "models.read", ("active_models",)),
    Port("training_backend", "training.read", ("running_jobs",)),
    Port(
        "evaluation_backend",
        "evaluation.read",
        ("accepted", "outcome_samples", "tests_passed"),
    ),
    Port("artifact_handler", "artifacts.read", ("registered_datasets",)),
    Port("project_profile", "profile.read", ("profile_version", "review_checks")),
    Port(
        "hardware_monitor",
        "machine.read",
        ("logical_cpus", "ram_free_mb", "disk_free_mb"),
    ),
    Port("developer_tool", "tools.read", ("active_tool_versions",)),
    Port("dashboard_module", "tasks.read", ("tasks", "integrated", "rollbacks")),
)


def registry(ports):
    by_key = {}
    for port in ports:
        for key in port.keys:
            require(key not in by_key, "ambiguous capability")
            by_key[key] = port
    return MappingProxyType(by_key)


HOST = registry(PORTS)


class Declaration(Strict):
    schema_version: int = Field(ge=2, le=2)
    api_version: int = Field(ge=1, le=1)
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{1,39}$")
    version: reg.Version
    project: reg.ID
    agent: Literal["codex", "kimi", "strata"]
    category: Category
    rationale: str = Field(min_length=12, max_length=300, pattern=r"^[^\x00-\x1f]+$")


class Dashboard(Declaration):
    kind: Literal["dashboard"]
    capabilities: list[Key] = Field(min_length=1, max_length=8)
    permissions: list[Permission] = Field(min_length=1, max_length=8)


def negotiate(spec, grants, host=HOST):
    require(
        spec.api_version == API
        and len(set(spec.capabilities)) == len(spec.capabilities)
        and all(k in host for k in spec.capabilities),
        "unsupported capability",
    )
    required = {host[k].permission for k in spec.capabilities}
    require(
        len(spec.permissions) == len(required)
        and set(spec.permissions) == required
        and required <= grants,
        "permission mismatch",
    )
    return reg.sha(
        reg.encode(
            [API, [(k, host[k].kind, host[k].permission) for k in spec.capabilities]]
        )
    )


GRANTS = frozenset(port.permission for port in PORTS)


DRIVER = Path(__file__).with_name("lab_rank_driver.py")


class Evaluator(Declaration):
    kind: Literal["evaluation"]
    backend: Literal["paired-ranking-v1"]
    permissions: list[Literal["ranking.evaluate"]] = Field(min_length=1, max_length=1)
    cutoffs: list[Annotated[int, Field(ge=1, le=200)]] = Field(
        min_length=1, max_length=3
    )

    @model_validator(mode="after")
    def ordered(self):
        require(
            self.cutoffs == sorted(set(self.cutoffs)),
            "distinct increasing cutoffs required",
        )
        return self


def contract(spec, driver=None):
    if spec.kind == "dashboard":
        return negotiate(spec, GRANTS)
    require(spec.kind == "evaluation" and spec.api_version == API, "unknown backend")
    if driver is None:
        driver = reg.regular(DRIVER, 65536)
    return reg.sha(
        reg.encode([API, spec.backend, spec.permissions, spec.cutoffs, reg.sha(driver)])
    )


class Metric(Strict):
    key: Key
    source: Kind
    value: int | None = Field(ge=0, le=2**53 - 1)


def catalog():
    return {
        "api_version": API,
        "evaluators": [
            {
                "backend": "paired-ranking-v1",
                "permission": "ranking.evaluate",
                "max_cutoffs": 3,
            }
        ],
        "ports": [
            {
                "kind": port.kind,
                "permission": port.permission,
                "capabilities": list(port.keys),
            }
            for port in PORTS
        ],
    }


def project_facts(e, pid, ns, keys, local):
    # All SQL is fixed. Never return rows, file names, raw vectors or handles.
    result = {}
    if "registered_datasets" in keys:
        result["registered_datasets"] = e.db.execute(
            "SELECT count(*) FROM lab_objects WHERE scope=? AND kind='dataset'", (ns,)
        ).fetchone()[0]
    if "running_jobs" in keys:
        result["running_jobs"] = e.db.execute(
            "SELECT count(*) FROM lab_runs WHERE scope=? AND status='RUNNING'", (ns,)
        ).fetchone()[0]
    if "active_models" in keys:
        result["active_models"] = e.db.execute(
            """SELECT count(*) FROM lab_objects WHERE scope=? AND kind='model'
            AND json_extract(body,'$.status')='ACTIVE'""",
            (ns,),
        ).fetchone()[0]
    if "active_tool_versions" in keys:
        result["active_tool_versions"] = e.db.execute(
            """SELECT count(*) FROM lab_objects WHERE scope=? AND kind='extension'
            AND json_extract(body,'$.kind')='tool' AND json_extract(body,'$.status')='ACTIVE'""",
            (ns,),
        ).fetchone()[0]
    if keys & {"profile_version", "review_checks"}:
        from . import profiles

        version, profile = profiles.stored(e, pid)
        result["profile_version"] = version
        result["review_checks"] = len(profile.review_checks)
    if "embedding_batch_limit" in keys:
        from .semantic_backends import ENCODER

        result["embedding_batch_limit"] = ENCODER.capabilities().get("batch_limit")
    for k in keys:
        if HOST[k].kind == "hardware_monitor":
            result[k] = local.get(k)
    return result


def render(spec, facts, metrics):
    # Only an exact provider/category cohort can contribute task data.
    negotiate(spec, GRANTS)
    rows = [
        r
        for r in metrics
        if r["provider"] == spec.agent and r["category"] == spec.category
    ]
    out = []
    for key in spec.capabilities:
        kind = HOST[key].kind
        if kind in {"provider_adapter", "dashboard_module", "evaluation_backend"}:
            value = sum(r["provider_tasks" if key == "tasks" else key] for r in rows)
            if key == "known_tokens" and (
                not rows
                or not all(
                    r["fully_measured_attempts"] == r["attempts"] and r["attempts"] > 0
                    for r in rows
                )
            ):
                value = None
        else:
            value = facts[key]
        out.append(Metric(key=key, source=kind, value=value).model_dump())
    return out


def preview(e, pid, ns, spec):
    from . import lab_metrics

    require(spec.project == pid and reg.scope(e, pid) == ns, "wrong project")
    negotiate(spec, GRANTS)
    keys = set(spec.capabilities)
    local = {}
    if any(HOST[k].kind == "hardware_monitor" for k in keys):
        import shutil

        import psutil

        local = {
            "logical_cpus": psutil.cpu_count(),
            "ram_free_mb": psutil.virtual_memory().available // 1048576,
            "disk_free_mb": shutil.disk_usage(e.root).free // 1048576,
        }
    return render(
        spec, project_facts(e, pid, ns, keys, local), lab_metrics.cohorts(e, pid)
    )


DENIALS = (
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    RuntimeError,
    OSError,
    sqlite3.Error,
    OverflowError,
)


def cards(e, pid, ns, metrics, local):
    """Pure control projection. Rendering never counts as a shadow or use call."""
    from . import lab_factory

    require(reg.scope(e, pid) == ns, "wrong project")
    result = []
    cursor = e.db.execute(
        """SELECT id,version,digest,body FROM lab_objects WHERE scope=? AND kind='extension'
        AND CASE WHEN json_valid(body) THEN json_extract(body,'$.kind')='dashboard'
        AND json_extract(body,'$.status')='ACTIVE' END ORDER BY id, version DESC LIMIT ?""",
        (ns, MAX_CARDS + 1),
    )
    rows = cursor.fetchall()
    for name, version, digest, body in rows[:MAX_CARDS]:
        try:
            row = json.loads(body, object_pairs_hook=reg.unique)
            require(
                (name, version, pid, digest)
                == (row["id"], row["version"], row["project"], row["digest"]),
                "mismatch",
            )
            spec = lab_factory.verify(e, ns, row)
            facts = project_facts(e, pid, ns, set(spec.capabilities), local)
            values = render(spec, facts, metrics)
            result.append(
                {
                    "id": spec.name,
                    "version": version,
                    "task": row["task"],
                    "agent": spec.agent,
                    "category": spec.category,
                    "permissions": spec.permissions,
                    "metrics": values,
                }
            )
        except DENIALS:
            continue
    require(reg.scope(e, pid) == ns, "project changed")
    return {
        "cards": result,
        "blocked": min(MAX_CARDS, len(rows)) - len(result),
        "truncated": len(rows) > MAX_CARDS,
    }


def main():
    """Offline SDK checks only. Does not open a project, database or credentials."""
    import argparse
    import sys

    from .lab_factory import parse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("catalog", "schema", "validate"))
    parser.add_argument("--kind", choices=("dashboard", "evaluation"))
    args = parser.parse_args()
    if args.action == "catalog":
        report = catalog()
    elif args.action == "schema":
        report = (
            Evaluator if args.kind == "evaluation" else Dashboard
        ).model_json_schema()
    else:
        try:
            raw = sys.stdin.buffer.read(16385)
            spec = parse(raw)
            require(
                spec.schema_version == 2 and (not args.kind or spec.kind == args.kind),
                "expected v2",
            )
            report = {
                "status": "COMPATIBLE",
                "digest": reg.sha(raw),
                "contract": contract(spec),
            }
        except DENIALS:
            parser.error("invalid or incompatible plugin manifest")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
