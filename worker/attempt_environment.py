"""Private, dispatch-time comparison keys. Never run a tool to identify it."""

import hashlib
import re
import sys
from pathlib import Path

from . import adapters, context, runtime, trees

SCHEMA = 1
SHA = re.compile("[0-9a-f]{64}")
ACCESS = ("NONE", "STATIC", "FILES", "SNAPSHOT", "PROPOSAL", "WORKSPACE")


def interface(t, cfg):
    if cfg._titles_only or t.get("triage") or t.get("script_name"):
        return "NONE"
    if cfg._static_read:
        return "STATIC"
    if t["owner"] == "strata":
        return "FILES"
    if cfg._proposal:
        return "PROPOSAL"
    if cfg._discard_workspace_changes:
        return "SNAPSHOT"
    return "WORKSPACE"


def asset_digest(name):
    # Only fixed runtime assets below. Never hash project or auth files.
    path = Path(__file__).with_name(name)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024**2:
        raise ValueError("unavailable runtime asset")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets(adapter, cfg, access):
    names = []
    if access not in {"STATIC", "NONE"}:
        names.append("inside.py")
    if isinstance(adapter, adapters.Kimi):
        names.extend(
            [
                "bridge.py",
                "reader.json" if cfg._static_read else "mcp.json",
                "reader.md" if cfg._static_read else "agent.md",
            ]
        )
    if isinstance(adapter, adapters.Codex):
        if not cfg._titles_only:
            names.append("bridge.py")
        if cfg.codex_request_metrics:
            names.append("codex_request.py")
    if adapter.id == "strata":
        names.append("strata.py")
    return {name: asset_digest(name) for name in names}


def capture(t, cfg, adapter):
    """Observe the resolved contract once, before retrieval or a possible failure."""
    from .read_reuse import CODE, executable_stamp

    access = interface(t, cfg)
    binaries = []
    if isinstance(adapter, adapters.Codex):
        binaries = [
            adapters.CODEX,
            adapters.CODEX.resolve().with_name("codex-code-mode-host"),
        ]
    elif isinstance(adapter, adapters.Kimi):
        binaries = [adapters.KIMI]
    elif isinstance(adapter, adapters.Llama):
        binaries = [adapter.binary, Path(cfg.local_gguf)]
    tools = {}
    if access not in {"STATIC", "NONE"}:
        if cfg._tools is None:
            return None
        for name in sorted(set(runtime.BASELINE + cfg._tools)):
            source = runtime.command(name)
            if source:
                tools[name] = executable_stamp(source)
    profile = t.get("profile") or {}
    strata = cfg.strata if t["owner"] == "strata" else None
    # Only a trusted local adapter can declare a pinned weights revision.
    # An alias or a CLI build alone cannot establish one.
    revision = adapter.model_revision
    if revision is not None and (
        not isinstance(revision, str) or not SHA.fullmatch(revision)
    ):
        return None
    signature = trees.digest(
        [
            "attempt-environment-v1",
            CODE,
            assets(adapter, cfg, access),
            sys.version,
            type(adapter).__module__,
            type(adapter).__qualname__,
            adapter.id,
            sorted(adapter.capabilities),
            revision,
            [executable_stamp(p) for p in binaries],
            access,
            tools,
            cfg.task_timeout,
            cfg.max_output_size,
            cfg.resource_limits.model_dump(),
            cfg.network_policy,
            cfg.isolation_backend,
            cfg.dependency_policy,
            cfg.max_review_iterations,
            cfg.require_user_approval,
            [
                strata.max_turns,
                strata.request_timeout_seconds,
                strata.model,
                strata.glimmer.model_dump() if strata.glimmer else None,
            ]
            if strata
            else None,
            context.selection(profile, t["owner"]),
            profile.get("required_tools", []),
            bool(t.get("read_index")),
            bool(t.get("shared_scope")),
            bool(t.get("local_only")),
            bool(t.get("sid")),
            t.get("phase"),
            bool(t.get("advisory")),
            bool(t.get("script_name")),
            cfg.local_order,
            cfg.npu_warm_seconds,
        ]
    )
    return {
        "schema": SCHEMA,
        "signature": signature,
        "access": access,
        "commands": len(tools)
        if access in {"SNAPSHOT", "PROPOSAL", "WORKSPACE"}
        else 0,
        "pinned": revision is not None,
        "timeout_seconds": cfg.task_timeout,
        "memory_mb": cfg.resource_limits.memory_mb,
        "cpu_percent": cfg.resource_limits.cpu_percent,
    }


def legacy(attempt):
    # A missing snapshot after rollout is a gap, even if dispatch failed very early.
    return "environment_schema" not in attempt and "execution_env" not in attempt


def key(attempt):
    """Missing and malformed snapshots are never evidence of comparability."""
    value = attempt.get("execution_env")
    if (
        type(attempt.get("environment_schema")) is not int
        or attempt["environment_schema"] != SCHEMA
        or not isinstance(value, dict)
        or type(value.get("schema")) is not int
        or value["schema"] != SCHEMA
        or not isinstance(value.get("signature"), str)
        or not SHA.fullmatch(value["signature"])
        or value.get("access") not in ACCESS
        or type(value.get("commands")) is not int
        or not 0 <= value["commands"] <= 4096
        or type(value.get("pinned")) is not bool
        or any(
            type(value.get(k)) is not int or not 1 <= value[k] <= limit
            for k, limit in (
                ("timeout_seconds", 7200),
                ("memory_mb", 16384),
                ("cpu_percent", 800),
            )
        )
    ):
        return ()
    return tuple(
        value[k]
        for k in (
            "signature",
            "access",
            "commands",
            "pinned",
            "timeout_seconds",
            "memory_mb",
            "cpu_percent",
        )
    )


def public(env, numbers):
    if not env:
        return None
    _, access, commands, pinned, timeout, memory, cpu = env
    return {
        "group": numbers.setdefault(env, len(numbers) + 1),
        "access": access,
        "commands": commands,
        "pinned": pinned,
        "timeout_seconds": timeout,
        "memory_mb": memory,
        "cpu_percent": cpu,
    }
