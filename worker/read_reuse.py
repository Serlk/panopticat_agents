"""Opt-in reuse for independent, closed-input static reads. Never a task approval."""

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

from pydantic import Field

from . import (
    adapters,
    board,
    context,
    experience,
    file_view,
    inspection,
    lab_workloads,
    local_order,
    profiles,
    registry,
    routing,
    supervision,
    trees,
)
from .admin import identity
from .context_delta import ContextOptions, chat_scope
from .engine import Job, closed_signature
from .policy import SENSITIVE_PATTERN, Strict, clean, load, require

TTL = 86400
VERSION = "closed-read-v1"
# Pin the code loaded by this daemon. Static reads cannot invoke project tools.
CODE = trees.digest(
    {
        name: hashlib.sha256(
            Path(__file__).with_name(name + ".py").read_bytes()
        ).hexdigest()
        for name in (
            "read_reuse",
            "engine",
            "inspection",
            "adapters",
            "runtime",
            "trees",
            "supervision",
            "context",
            "skill_graph",
            "routing",
            "profiles",
            "policy",
        )
    }
)


class ReadPart(Strict):
    paths: list[str] = Field(min_length=1, max_length=16)
    task: str = Field(min_length=1, max_length=4096)
    criteria: list[str] = Field(min_length=1, max_length=16)
    category: profiles.Category = "source_analysis"
    required_skills: list[profiles.Name] = Field(default_factory=list, max_length=8)


def executable_stamp(path):
    try:
        s = path.stat()
        return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    except FileNotFoundError:
        return None


def toolchain(e):
    versions = {}
    for key, path in (("codex", adapters.CODEX), ("kimi", adapters.KIMI)):
        adapter = e.providers.adapters.get(key)
        if not adapter:
            continue
        versions[key] = [
            type(adapter).__module__,
            type(adapter).__qualname__,
            adapter.models(e.cfg),
            sorted(adapter.capabilities),
            adapter.pool,
            executable_stamp(path),
        ]
    helper = adapters.CODEX.resolve().with_name("codex-code-mode-host")
    mounted = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("bridge.py", "reader.md", "reader.json", "codex_request.py")
    }
    return trees.digest(
        [
            VERSION,
            CODE,
            sys.version,
            versions,
            executable_stamp(helper),
            mounted,
            e.cfg.model_dump(mode="json"),
        ]
    )


def scope(e, pid, ref, rev):
    if getattr(e, "live_memory_config", False):
        require(load().model_dump() == e.cfg.model_dump(), "configuration changed")
    require(
        registry.current(e) == pid
        and not e.archived(pid)
        and e.providers.data_allowed({"project": pid}, "codex", client=True),
        "client access denied",
    )
    chat_scope(e, pid, ContextOptions(chat_ref=ref))
    session = board.lookup(e, "turn-" + ref[5:])["session"]
    project = e.project(pid)
    base, branch = trees.pinned(project)
    require(base == rev, "base changed")
    version, profile = profiles.stored(e, pid)
    require(profile.lifecycle_stage not in ("PAUSED", "ARCHIVED"), "project paused")
    policy = profiles.effective(e, profile)["values"]
    return trees.digest(
        [
            pid,
            session,
            identity(project.root),
            branch,
            version,
            profile.model_dump(mode="json"),
            policy,
            e.options()["mode"],
            context.tools(policy["tools"]),
            sorted(project.exclude),
            toolchain(e),
        ]
    )


def prepare(e, pid, ref, rev, part, binding):
    require(part.category not in profiles.OWNED, "primary role required")
    require(len(set(part.paths)) == len(part.paths), "duplicate paths")
    grant = e.project(pid)
    for path in part.paths:
        require(
            file_view.permitted(
                path,
                grant.exclude,
                pid == "vehicledemo" or grant.root.name.casefold() == "vehicledemo",
            ),
            "unsafe input",
        )
    job = Job(
        project=pid,
        kind="analyze",
        role="researcher",
        mode="SAFE",
        static_read=True,
        expected_revision=rev,
        **part.model_dump(),
    )
    fields = job.request_fields()
    fields.pop("expected_revision")
    require(
        len(trees.pack(job.model_dump())) <= 16000
        and not SENSITIVE_PATTERN.search(trees.pack(job.model_dump())),
        "sensitive or oversized task",
    )
    # Do not score providers or read the entire job history on a cache hit.
    # Engine.submit still performs full routing on every miss.
    profile = profiles.stored(e, pid)[1]
    required = set(job.required_skills) | set(
        routing.rule_for(profile, job.category).required_skills
    )
    selected = {
        agent: context.selected(e, profile, job.category, required, agent)
        for agent in ("kimi", "codex")
    }
    reviewer_skills = routing.rule_for(profile, "source_analysis").required_skills
    reviewer = context.selected(e, profile, "source_analysis", reviewer_skills, "codex")
    key = trees.digest([binding, fields, selected, reviewer])
    job.request_id = trees.digest([VERSION, key, rev, ref])[:32]
    return job, {"scope": binding, "key": key, "tools": toolchain(e)}


def proof(source, review):
    return trees.digest(
        [
            VERSION,
            source["read_contract"],
            supervision.analysis_stamp(source),
            source["codex_rating"],
            supervision.analysis_stamp(review),
            review["advisory"],
            review["analysis_verdict"],
        ]
    )


def inspected(e, t, hashes, version, tools):
    if not (
        t.get("static_read")
        and t.get("shared_scope")
        and t["mode"] == "SAFE"
        and not t.get("cleaned")
        and not t.get("iterations")
        and not t.get("feedback")
        and t["profile"]["version"] == version
        and not routing.changed(e, t)
        and t["expected_revision"] == t["base_revision"]
        and len(t["attempts"]) == 1
        and t["attempts"][0].get("read_environment") == [tools, tools]
        and e.providers.data_allowed(t, t["owner"])
    ):
        return False
    record = t["attempts"][0]["inspection"]
    selected = context.selection(t["profile"], t["owner"])
    return (
        record["static_read"] is True
        and record["files_read"] == hashes
        and set(record["selected"]) == set(selected)
        and context.required_reads(t["profile"], t["owner"])
        <= set(record["skills_read"])
        <= set(selected)
    )


def verified(e, source, contract, files, now):
    pid = source["project"]
    rating = source["codex_rating"]
    review = e.task(rating["task"])
    version, profile = profiles.stored(e, pid)
    digest = trees.digest(files)
    hashes = {
        path: hashlib.sha256(trees.raw(entry)).hexdigest()
        for path, entry in files.items()
    }
    if not (
        e.cfg.codex_supervision
        and profile.kimi_enabled
        and source["owner"] == "kimi"
        and source["read_contract"] == contract
        and source["read_proof"] == proof(source, review)
        and source["result_revision"] == source["base_hash"] == digest
        and source.get("omitted") == {"": "outside_scope"}
        and now - TTL
        <= source["attempts"][0]["at"]
        <= source["attempts"][0]["end"]
        <= rating["at"]
        <= now
        and review["project"] == pid
        and review["paths"] == source["paths"]
        and set(source["paths"]) == set(files)
        and review["advisory"]["digest"] == digest
        and review["base_revision"] == source["base_revision"]
        and review["branch"] == source["branch"]
        and e.providers.data_allowed(source, "codex", client=True)
        and e.providers.data_allowed(review, "codex", client=True)
        and review["root"] == source["root"]
        and review["advisory"]["closed_read"] == contract["key"]
        and review["advisory"]["policy"]
        == source["scope_policy"]
        == trees.digest(sorted(e.project(pid).exclude))
        and rating["value"] == supervision.verdict(review) == 1
        and experience.analysis_record(source, {review["task_id"]: review}, now)
        == ("ANALYSIS_RATED", rating)
        and contract["tools"] == toolchain(e)
        and inspected(e, source, hashes, version, contract["tools"])
        and inspected(e, review, hashes, version, contract["tools"])
        and e.providers.data_allowed(source, "codex")
        and not SENSITIVE_PATTERN.search(source["summary"].encode())
    ):
        return
    e.providers.check_reviewer(source, "codex")
    # Cache lookup must never alter task state, even for damaged storage.
    # Supervision reads this original snapshot. It has no second workspace
    # snapshot of its own. Both inspection records above must match its bytes.
    folder = e.folder(source["task_id"])
    if folder.is_symlink():
        return
    for filename in (source.get("base_file", "base.json"), digest + ".json"):
        path = folder / filename
        if (
            path.parent != folder
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > e.cfg.bound * 2 + 65536
            or json.loads(path.read_bytes()) != files
        ):
            return
    return {
        "status": "REUSED",
        "source_task": source["task_id"],
        "review_task": review["task_id"],
        "source_revision": source["base_revision"],
        "dependency_digest": digest,
        "verified_at": rating["at"],
        "untrusted_summary": clean(source["summary"], 1200),
        "truncated": len(source["summary"]) > 1200,
    }


def candidates(e, pid, binding):
    rows = e.db.execute(
        "SELECT body FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT 128", (pid,)
    )
    result = {}
    for row in rows:
        t = json.loads(row[0])
        if t.get("read_proof") and t.get("read_contract", {}).get("scope") == binding:
            result.setdefault(t["read_contract"]["key"], {}).setdefault(
                t.get("result_revision"), t["task_id"]
            )
    return result


async def similar(e, parts):
    # Local, optional, advisory only. A score never enters the reuse key.
    if (
        len(parts) < 2
        or not local_order.enabled(e)
        or not local_order.present()
        or e.options()["paused"]
        or local_order.NPU.locked()
    ):
        return []
    try:
        async with asyncio.timeout(1):
            pairs = (
                await lab_workloads.accelerated(
                    e, local_order.encode, [clean(p.task, 120) for p in parts]
                )
            )["pairs"]
        return [{"parts": [a, b], "score": score} for a, b, score in pairs]
    except (ValueError, TimeoutError, OSError, asyncio.IncompleteReadError):
        return []


def bound_request(e, job, ref, contract):
    row = e.db.execute(
        "SELECT task,signature FROM dispatch_requests WHERE project=? AND request_id=?",
        (job.project, job.request_id),
    ).fetchone()
    if row:
        signature = closed_signature(job, ref, contract)
        require(row[1] in (signature, "reuse:" + signature), "request id conflict")
    return row


def record_hit(e, source, job, ref, contract):
    # A request used for a hit must never dispatch a different job on retry.
    # An original submission keeps its signature and can still be collected.
    signature = closed_signature(job, ref, contract)
    alias = "reuse:" + signature
    with e.transaction():
        row = bound_request(e, job, ref, contract)
        if row:
            require(row[0] == source["task_id"], "request id conflict")
        else:
            e.db.execute(
                "INSERT INTO dispatch_requests VALUES(?,?,?,?)",
                (job.project, job.request_id, source["task_id"], alias),
            )
        e.emit(
            "ANALYSIS_REUSED",
            source,
            source="orchestrator",
            agent="orchestrator",
            key=f"reuse-{job.project}-{job.request_id}",
            payload={
                "cross_revision": job.expected_revision != source["base_revision"]
            },
        )


async def batch(e, pid, ref, rev, parts, semantic=False, *, request_id=None):
    require(
        1 <= len(parts) <= 8
        and len(trees.pack([p.model_dump() for p in parts])) <= 32768,
        "batch size",
    )
    binding = scope(e, pid, ref, rev)

    def prepared():
        requests = [prepare(e, pid, ref, rev, p, binding) for p in parts]
        if request_id is not None:
            require(len(parts) == 1, "request id requires a single read")
            job, contract = requests[0]
            requests[0] = (
                Job.model_validate(job.model_dump() | {"request_id": request_id}),
                contract,
            )
        return requests

    requests = prepared()
    prior = candidates(e, pid, binding)
    # A replay targets its original source even after a newer proof for the
    # same inputs, or when the source has left the recent discovery window.
    for job, contract in requests:
        row = bound_request(e, job, ref, contract)
        if row:
            key = contract["key"]
            prior.pop(key, None)
            original = e.task(row[0])
            require(
                original["project"] == pid
                and original.get("read_contract") == contract,
                "request id conflict",
            )
            if original.get("read_proof"):
                prior[key] = {original["result_revision"]: row[0]}
    hints = await similar(e, parts) if semantic else []
    # Git object reads may yield. Publish nothing and dispatch nothing before
    # revalidating the chat, HEAD, current profile and skill selection.
    evidence = {}
    unavailable = set()
    seen = set()
    for job, contract in requests:
        key = contract["key"]
        if key not in prior or key in seen:
            continue
        seen.add(key)
        omitted = {}
        project = e.project(pid)
        try:
            files = await asyncio.to_thread(
                trees.snapshot,
                project,
                rev,
                min(e.cfg.bound, len(job.paths) * inspection.MAX_FILE),
                omitted=omitted,
                scoped=job.paths,
            )
        except (ValueError, OSError, TimeoutError):
            unavailable.add(key)
            continue
        if set(files) != set(job.paths) or omitted != {"": "outside_scope"}:
            unavailable.add(key)
            continue
        source_id = prior[key].get(trees.digest(files))
        if source_id:
            evidence[key] = (source_id, files)
    require(
        scope(e, pid, ref, rev) == binding and requests == prepared(), "scope changed"
    )
    results = []
    for job, contract in requests:
        key = contract["key"]
        if key in unavailable:
            results.append({"status": "INPUT_UNAVAILABLE", "requested_revision": rev})
            continue
        row = bound_request(e, job, ref, contract)
        hit = None
        if key in evidence:
            try:
                source_id, files = evidence[key]
                require(not row or row[0] == source_id, "request binding changed")
                source = e.task(source_id)
                hit = verified(e, source, contract, files, time.time())
            except (ValueError, KeyError, IndexError, OSError, TypeError):
                pass  # Incomplete evidence is a miss. Ordinary admission still applies.
        if hit:
            record_hit(e, source, job, ref, contract)
            results.append({**hit, "requested_revision": rev})
        else:
            require(
                not row or not row[1].startswith("reuse:"), "reuse receipt unavailable"
            )
            task = e.submit(
                job, shared_scope=True, chat_ref=ref, read_contract=contract
            )
            results.append({k: task[k] for k in ("task_id", "status", "base_revision")})
    return {"parts": results, "similarity_hints": hints}
