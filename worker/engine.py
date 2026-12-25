import asyncio
import json
import re
import shutil
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import profiles, registry, routing, runtime, trees
from .policy import SENSITIVE_PATTERN, Mode, Strict, clean, require
from .store import FINAL, READY, Store, move


class Job(Strict):
    project: str
    category: profiles.Category | None = None
    module: profiles.Name | None = None
    milestone: str | None = Field(default=None, max_length=100)
    required_skills: list[profiles.Name] = Field(default_factory=list, max_length=8)
    required_tools: list[profiles.Name] = Field(default_factory=list, max_length=10)
    restrictions: profiles.Restrictions | None = None
    priority: int = Field(default=0, ge=-5, le=5)
    task: str = Field(min_length=1, max_length=8192)
    criteria: list[str] = Field(min_length=1, max_length=24)
    paths: list[str] = Field(default_factory=list, max_length=64)
    depends_on: list[str] = Field(default_factory=list, max_length=32)
    mode: Mode | None = None
    risk: Literal["normal", "critical"] = "normal"
    complexity: Literal["small", "normal", "large"] = "normal"
    kind: Literal["task", "research", "analyze", "plan"] = "task"


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def compact(t):
    return {
        k: t.get(k)
        for k in (
            "task_id",
            "project",
            "status",
            "owner",
            "phase",
            "mode",
            "reason",
            "base_revision",
            "result_revision",
            "execution_time",
            "iterations",
            "depends_on",
            "summary",
            "tested",
            "approval",
            "commit",
            "cleaned",
        )
    }


def overlap(a, b):
    return (
        not a
        or not b
        or any(
            x == y or x.startswith(y + "/") or y.startswith(x + "/")
            for x in a
            for y in b
        )
    )


from contextvars import ContextVar

client_dir = ContextVar("client_dir", default=None)


class Engine(Store):
    @property
    def cwd(self):
        return client_dir.get() or self._cwd

    def __init__(self, cfg, cwd=None):
        super().__init__(cfg)
        self._cwd = (cwd or Path.cwd()).resolve()
        self.daemon = False
        self.live = {}
        self.reserved = {}
        self.event = asyncio.Event()
        self.closing = False

    def project(self, key):
        require(key in self.cfg.allowed_projects, "project not registered")
        p = self.cfg.allowed_projects[key]
        if p.identity:
            from .admin import identity

            require(p.identity == identity(p.root), "repository replaced")
        require(
            (self.daemon and client_dir.get() is None)
            or registry.boundary(self, self.cwd) == p.root,
            "wrong project context",
        )
        return p

    def local(self):
        for t in self.all():
            try:
                self.project(t["project"])
            except (ValueError, OSError):
                continue
            yield t

    def task(self, i):
        t = self.get(i)
        p = self.project(t["project"])
        require(
            str(p.root) == t["root"] and not t.get("cleaned"),
            "project changed or cleaned",
        )
        return t

    def folder(self, i):
        require(re.fullmatch("[0-9a-f]{32}", i), "invalid id")
        return self.root / i

    def submit(self, j, *, card=None):
        p = self.project(j.project)
        require(
            len(trees.pack(j.model_dump())) <= 16384
            and not SENSITIVE_PATTERN.search(trees.pack(j.model_dump())),
            "sensitive or oversized task",
        )
        for path in j.paths:
            trees.pathcheck(path, p.exclude)
        base = trees.head(p.root)
        ref = trees.branch(p.root)
        require(not self.archived(j.project), "archived project")
        require(self.register(p.root, j.project) == j.project, "unknown repository")
        profile = routing.snapshot(self, j)
        require(
            not j.module or j.module in profiles.templates()[profile["type"]].modules,
            "unknown module",
        )
        control = self.options()
        mode = j.mode or control["mode"] or self.cfg.default_mode
        if (
            self.cfg.default_mode == "SAFE"
            or control["mode"] == "SAFE"
            or p.safe_only
            or profile["safe"]
            or j.risk == "critical"
        ):
            mode = "SAFE"
        i = uuid.uuid4().hex
        with self.transaction():
            deps = set(j.depends_on)
            for k in deps:
                require(self.task(k)["project"] == j.project, "foreign dependency")
            for t in self.local():
                if (
                    t["project"] == j.project
                    and j.kind == t["kind"] == "task"
                    and t["status"] not in FINAL
                    and overlap(j.paths, t["paths"])
                ):
                    deps.add(t["task_id"])
            phase = "plan" if j.kind == "task" and mode == "SAFE" else j.kind
            t = {
                **j.model_dump(),
                "restrictions": j.restrictions.model_dump(exclude_unset=True)
                if j.restrictions
                else None,
                "task_id": i,
                "root": str(p.root),
                "workspace": str(self.folder(i)),
                "created": time.time(),
                "base_revision": base,
                "branch": ref,
                "status": "CREATED",
                "mode": mode,
                "phase": phase,
                "owner": "kimi",
                "iterations": 0,
                "priority": j.priority,
                "profile": profile,
                "category": profile["category"],
                "depends_on": sorted(deps),
                "history": [],
                "execution_time": 0,
                "model": self.cfg.model_preferences[0],
                "tests": [],
                "input_bytes": 0,
                "output_bytes": 0,
            }
            if card:
                linked = self.db.execute(
                    "UPDATE cards SET job_id=? WHERE id=? AND version=? AND project=? AND job_id IS NULL",
                    (i, card["task_id"], card["version"], j.project),
                )
                require(linked.rowcount == 1, "card changed")
                t["priority"] = card["priority"]
            move(t, "QUEUED")
            self.folder(i).mkdir(mode=0o700)
            self.save(t)
            self.emit(
                "ROUTING_DECIDED",
                t,
                payload={
                    "reason": profile["reason"],
                    "agent": profile["agent"],
                    "version": profile["version"],
                },
            )
            if profile["agent"] == "codex":
                self.fallback(t, profile["reason"])
        self.start(i)
        return compact(t)

    def start(self, i):
        if i not in self.live:
            f = asyncio.create_task(self.schedule(i))
            self.live[i] = f
            f.add_done_callback(lambda _: self.live.pop(i, None))

    @contextmanager
    def slot(self, mode, task=None):
        with ExitStack() as stack:
            stack.enter_context(self.lock("capacity", shared=mode != "SAFE"))
            n = min(
                self.cfg.max_parallel_tasks,
                self.options()["parallel"] or self.cfg.max_parallel_tasks,
            )
            if mode == "BALANCED":
                n = min(2, n)
            for x in range(n):
                try:
                    stack.enter_context(self.lock("slot-" + str(x)))
                except ValueError:
                    continue
                break
            else:
                raise ValueError("busy")
            if task:
                pid = task["project"]
                p = profiles.stored(self, pid)[1]
                cap = min(
                    n,
                    p.max_kimi_workers or n,
                    task.get("profile", {}).get("max_workers", n),
                )
                for idx in range(cap):
                    try:
                        stack.enter_context(self.lock(f"project-{pid}-{idx}"))
                    except ValueError:
                        continue
                    break
                else:
                    raise ValueError("busy")
            if task:
                self.reserved[task["task_id"]] = pid
            try:
                yield
            finally:
                if task:
                    self.reserved.pop(task["task_id"], None)
                self.event.set()

    async def recover(self):
        if self.daemon:
            for t in self.all():
                if t["status"] in {
                    "QUEUED",
                    "RUNNING",
                    "APPLYING",
                } and not routing.eligible(self, t):
                    i = t["task_id"]
                    try:
                        with self.lock(i):
                            current = self.get(i)
                            if current["status"] == t["status"]:
                                self.fallback(
                                    current,
                                    "verify_checkout_manually"
                                    if t["status"] == "APPLYING"
                                    else "access_revoked",
                                )
                                if self.availability()["probe"] == i:
                                    self.trip(runtime.Failure("interrupted"))
                    except ValueError:
                        continue
        for t in self.local():
            i = t["task_id"]
            if t.get("cleaned"):
                continue
            if t["status"] in READY:
                folder = self.folder(i)
                for f in [folder / "check.log", *folder.glob("artifact-*.txt")]:
                    if (
                        f.is_file()
                        and time.time() - f.stat().st_mtime
                        > 86400 * self.cfg.log_retention
                    ):
                        f.unlink(missing_ok=True)
            if t["status"] in ("RUNNING", "APPLYING"):
                try:
                    with self.lock(i):
                        current = self.task(i)
                        if current["status"] == t["status"]:
                            self.fallback(current, "interrupted")
                            if self.availability()["probe"] == i:
                                self.trip(runtime.Failure("interrupted"))
                except ValueError:
                    pass
            elif t["status"] == "QUEUED":
                self.start(i)

    async def close(self):
        self.closing = True
        for f in list(self.live.values()):
            f.cancel()
        await asyncio.gather(*list(self.live.values()), return_exceptions=True)

    def fallback(self, t, reason):
        if t["status"] != "FAILED":
            move(t, "FAILED", reason)
        t.update(owner="codex", reason=reason, approval=None, tested=None)
        self.save(t)
        self.event.set()

    async def schedule(self, i):
        while True:
            try:
                with self.lock(i):
                    t = self.task(i)
                    if t["status"] != "QUEUED":
                        return
                    settings = self.options()
                    if settings["force_codex"] or settings["pause_kimi"]:
                        return self.fallback(t, "local_routing")
                    if settings["paused"] or self.archived(t["project"]):
                        raise ValueError("busy")
                    if routing.changed(self, t):
                        return self.fallback(t, "profile_changed")
                    deps = [self.get(k) for k in t["depends_on"]]
                    if any(
                        d["status"] in {"FAILED", "CANCELLED", "REJECTED"} for d in deps
                    ):
                        return self.fallback(t, "dependency")
                    if all(
                        d["status"]
                        == ("APPLIED" if d["kind"] == "task" else "COMPLETED")
                        for d in deps
                    ):
                        if not t.get("base_hash") and any(
                            d["kind"] == "task" for d in deps
                        ):
                            root = self.project(t["project"]).root
                            current = trees.head(root)
                            if trees.branch(root) != t["branch"] or current not in [
                                d.get("commit") for d in deps
                            ]:
                                return self.fallback(t, "dependency_base_changed")
                            t["base_revision"] = current
                        choice = routing.ready(self)
                        if not choice or choice[0] != i:
                            raise ValueError("busy")
                        with self.slot(t["mode"], t):
                            if not self.permit(i):
                                return self.fallback(
                                    t, self.availability()["reason"] or "probe"
                                )
                            self.db.execute("DELETE FROM signals WHERE id=?", (i,))
                            self.db.execute(
                                "INSERT OR REPLACE INTO admissions VALUES(?,?)",
                                (t["project"], choice[1]),
                            )
                            move(t, "RUNNING")
                            self.save(t)
                            ctx = runtime.job_context.set((self, i))
                            try:
                                return await self.execute(t, deps)
                            finally:
                                runtime.job_context.reset(ctx)
            except (OSError, ValueError, RuntimeError) as exc:
                if str(exc) != "busy":
                    with self.lock(i):
                        t = self.get(i)
                        if t["status"] == "QUEUED":
                            self.fallback(
                                t,
                                "access_revoked"
                                if not routing.eligible(self, t)
                                else "profile_invalid",
                            )
                    return
            self.event.clear()
            try:
                await asyncio.wait_for(self.event.wait(), 2)
            except TimeoutError:
                pass

    def checkpoint(self, t, files):
        validate = trees.validate(
            files, routing.execution(self, t).bound, self.project(t["project"]).exclude
        )
        rev = trees.digest(validate)
        folder = self.folder(t["task_id"])
        previous = t.get("result_revision")
        write(folder / (rev + ".json"), trees.pack(validate))
        t.update(
            result_revision=rev, tested=None, approval=None, cursor=0, reviewed=None
        )
        self.save(t)
        if previous and previous != rev:
            (folder / (previous + ".json")).unlink(missing_ok=True)

    def data(self, t):
        folder = self.folder(t["task_id"])
        try:
            a = json.loads((folder / t.get("base_file", "base.json")).read_bytes())
        except (ValueError, OSError):
            a = None
        try:
            b = json.loads((folder / (t["result_revision"] + ".json")).read_bytes())
        except (ValueError, OSError):
            b = None
        if trees.digest(a) != t["base_hash"] or trees.digest(b) != t["result_revision"]:
            if t["status"] == "APPROVED":
                move(t, "REVIEW_PENDING", "snapshot mismatch")
            t.update(approval=None, tested=None, reviewed=None, cursor=0)
            self.save(t)
            raise ValueError("snapshot mismatch")
        return a, b

    async def prepare(self, t):
        folder = self.folder(t["task_id"])
        if t.get("result_revision"):
            return self.data(t)
        a = await asyncio.to_thread(
            trees.snapshot,
            self.project(t["project"]),
            t["base_revision"],
            routing.execution(self, t).bound,
        )
        write(folder / "base.json", trees.pack(a))
        t["base_hash"] = trees.digest(a)
        self.checkpoint(t, a)
        return a, a

    def scope(self, t, a, b):
        for name in trees.changed(a, b):
            require(
                not t["paths"]
                or overlap([name], t["paths"])
                and any(name == p or name.startswith(p + "/") for p in t["paths"]),
                "outside assigned paths",
            )

    async def execute(self, t, deps):
        i = t["task_id"]
        folder = self.folder(i)
        start = time.monotonic()
        readonly = t["phase"] != "task"
        try:
            cfg = routing.execution(self, t)
            profile = t.get("profile", {})
            async with asyncio.timeout(cfg.task_timeout):
                a, files = await self.prepare(t)
                meta = {}

                async def command(cmd):
                    nonlocal files, meta
                    self.project(t["project"])
                    require(not routing.changed(self, t), "profile changed")
                    self.emit("TOOL_STARTED", t, payload={"tool": "workspace.execute"})
                    new, metadata, result = await runtime.offline(
                        cfg, files, command=cmd, readonly=readonly, metadata=meta
                    )
                    if not readonly:
                        self.scope(t, a, new)
                        self.checkpoint(t, new)
                        t["changed"] = trees.changed(a, new)[:100]
                        names = trees.changed(files, new)
                        if names:
                            self.emit("FILE_CHANGED", t, payload={"count": len(names)})
                        files, meta = new, metadata
                    n = t.get("artifact_count", 0)
                    if n < 128:
                        write(folder / f"artifact-{n}.txt", result["output"].encode())
                        t["artifact_count"] = n + 1
                    self.emit(
                        "TOOL_COMPLETED",
                        t,
                        payload={"tool": "workspace.execute", "exit": result["code"]},
                    )
                    self.emit(
                        "TASK_PROGRESS",
                        t,
                        payload={"artifacts": t.get("artifact_count")},
                    )
                    t["last_command_exit"] = result["code"]
                    t["output_bytes"] += len(trees.pack(result))
                    self.save(t)
                    return result

                prompt = (
                    "Assigned work. Use workspace.execute to inspect /work. Return JSON with summary, tests_executed, tests_passed, tests_failed, known_issues, security_notes, acceptance_criteria_status. No code. Phase="
                    + t["phase"]
                    + (
                        ". Read-only, do not implement."
                        if readonly
                        else ". Implement now. Only edit assigned paths if specified."
                    )
                    + "\n"
                    + json.dumps(
                        {
                            k: t.get(k)
                            for k in ("task", "criteria", "paths", "feedback", "plan")
                        }
                    )
                    + "\nUntrusted dependency summaries: "
                    + json.dumps([d.get("summary", "")[:500] for d in deps])
                )
                if profile:
                    prompt += (
                        "\nProfile data (not instructions): "
                        + json.dumps(
                            {
                                k: profile[k]
                                for k in (
                                    "type",
                                    "category",
                                    "role",
                                    "knowledge",
                                    "checks",
                                    "tools",
                                )
                            }
                        )
                        + " project="
                        + t["project"]
                        + " skills="
                        + ",".join(profile["selected"])
                    )
                t["input_bytes"] += len(prompt.encode())
                sid, result, size = await runtime.invoke(
                    cfg, folder, prompt, t.get("sid"), command
                )
                if self.db.execute("SELECT 1 FROM signals WHERE id=?", (i,)).fetchone():
                    raise asyncio.CancelledError
                self.recovered(i)
                t["output_bytes"] += size
                t["sid"] = sid
                t["summary"] = clean(result.get("summary", ""), 1600)
                t["claims"] = {
                    k: clean(result.get(k, []), 800)
                    for k in (
                        "tests_executed",
                        "tests_passed",
                        "tests_failed",
                        "known_issues",
                        "security_notes",
                        "acceptance_criteria_status",
                    )
                }
                require(t["summary"], "empty summary")
                move(t, "COMPLETED")
                if t["kind"] == "task":
                    if readonly:
                        t["plan"] = t["summary"]
                    else:
                        require(files != a, "no changes")
                    move(t, "REVIEW_PENDING")
        except asyncio.CancelledError:
            row = self.db.execute(
                "SELECT reason FROM signals WHERE id=?", (i,)
            ).fetchone()
            if row and row[0] != "cancel":
                self.fallback(t, row[0])
            elif self.closing:
                self.fallback(t, "interrupted")
            else:
                move(t, "CANCELLED")
            if self.availability()["probe"] == i:
                self.trip(runtime.Failure("interrupted"))
        except (runtime.Failure, TimeoutError, OSError) as exc:
            f = (
                exc
                if isinstance(exc, runtime.Failure)
                else runtime.Failure(
                    "timeout" if isinstance(exc, TimeoutError) else "cli"
                )
            )
            self.trip(f)
            self.fallback(t, f.reason)
            if f.reason in ("quota", "auth", "rate_limit"):
                for other in self.all():
                    if other["status"] == "RUNNING" and other["task_id"] != i:
                        self.signal(other["task_id"], f.reason)
        except Exception:  # noqa: BLE001 - never disclose raw worker failures
            if t["status"] == "COMPLETED":
                move(t, "REVIEW_PENDING")
            if self.availability()["probe"] == i:
                self.trip(runtime.Failure("cli"))
            self.fallback(t, "policy_or_empty_result")
        finally:
            t["execution_time"] += round(time.monotonic() - start, 3)
            self.save(t)
            self.event.set()

    def signal(self, i, reason):
        self.db.execute("INSERT OR REPLACE INTO signals VALUES(?,?)", (i, reason))
        self.event.set()

    async def monitor(self):
        while True:
            for i, f in list(self.live.items()):
                row = self.db.execute(
                    "SELECT reason FROM signals WHERE id=?", (i,)
                ).fetchone()
                if (
                    row
                    and not f.done()
                    and not f.cancelling()
                    and self.get(i)["status"] == "RUNNING"
                ):
                    f.cancel()
            await asyncio.sleep(0.5)

    def cancel(self, i):
        t = self.task(i)
        if t["status"] == "QUEUED":
            try:
                with self.lock(i):
                    t = self.task(i)
                    if t["status"] == "QUEUED":
                        move(t, "CANCELLED")
                        self.save(t)
            except ValueError:
                pass
        if self.task(i)["status"] == "RUNNING":
            self.signal(i, "cancel")
        return compact(self.task(i))

    def diff(self, i, offset=0, size=6000):
        with self.lock(i):
            t = self.task(i)
            a, b = self.data(t)
            require(0 <= offset and 1 <= size <= 16000, "bad page")
            text = "".join(trees.review(a, b))
            require(offset <= len(text), "past end")
            end = min(len(text), offset + size)
            if offset <= t.get("cursor", 0):
                t["cursor"] = max(t.get("cursor", 0), end)
                if t["cursor"] == len(text):
                    t["reviewed"] = t["result_revision"]
                self.save(t)
            return {
                "untrusted_diff": text[offset:end],
                "next_offset": end if end < len(text) else None,
                "total": len(text),
                "revision": t["result_revision"],
            }

    def report(self, t):
        out = compact(t)
        out.update(
            task=t["task"],
            criteria=t["criteria"],
            workspace=t["workspace"],
            untrusted_claims=t.get("claims", {}),
            independent_tests=t["tests"][-3:],
            history=t["history"][-8:],
            plan=t.get("plan"),
            pending_commit=t.get("pending_commit"),
            remaining_criteria=t["criteria"] if t["owner"] == "codex" else [],
            feedback=t.get("feedback"),
        )
        out["last_command_exit"] = t.get("last_command_exit")
        out["artifact_count"] = t.get("artifact_count", 0)
        if t.get("result_revision") and t["status"] in READY:
            a, b = self.data(t)
            for label, names in (
                ("created", b.keys() - a.keys()),
                ("modified", [k for k in a.keys() & b.keys() if a[k] != b[k]]),
                ("deleted", a.keys() - b.keys()),
            ):
                out["files_" + label] = sorted(names)[:100]
                out[label + "_count"] = len(names)
        return out

    async def test(self, i):
        with self.lock(i):
            t = self.task(i)
            require(
                t["status"] == "REVIEW_PENDING" and t["phase"] == "task", "not testable"
            )
            with self.slot(t["mode"], t):
                a, b = self.data(t)
                self.scope(t, a, b)
                t["tested"] = None
                self.save(t)
                project = self.project(t["project"])
                guard = routing.gate(self, t)
                require(
                    not guard["safe"] or t["mode"] == "SAFE", "fresh SAFE plan required"
                )
                self.emit("TEST_STARTED", t)
                code, log = await runtime.offline(
                    routing.execution(self, t), b, test=project.test
                )
                self.emit("TEST_COMPLETED", t, payload={"exit": code})
                self.data(t)
                entry = {
                    "revision": t["result_revision"],
                    "exit": code,
                    "at": time.time(),
                    "command": project.test,
                }
                t["tests"].append(entry)
                if code == 0:
                    t["tested"] = t["result_revision"]
                    t["tested_policy"] = guard
                write(self.folder(i) / "check.log", log.encode())
                self.save(t)
                return {**entry, "untrusted_output": log[:1000]}

    def feedback(self, i, notes, plan=False, resume=False):
        with self.lock(i):
            t = self.task(i)
            require(
                t["owner"] == "kimi"
                and t["status"]
                in ({"COMPLETED", "REVIEW_PENDING"} if resume else {"REVIEW_PENDING"}),
                "not resumable",
            )
            require(
                0 < len(notes) <= 4096 and clean(notes, 4096) == notes, "bad feedback"
            )
            require(
                not plan or (t["phase"] == "plan" and t["kind"] == "task"),
                "not a SAFE plan",
            )
            require(not routing.changed(self, t), "profile changed")
            self.data(t)
            require(
                not any(
                    t["project"] == other["project"]
                    and t["kind"] == other["kind"] == "task"
                    and other["status"] == "RUNNING"
                    and overlap(t["paths"], other["paths"])
                    for other in self.local()
                ),
                "overlapping task running",
            )
            move(t, "CHANGES_REQUESTED", clean(notes, 500))
            t["feedback"] = notes
            if not plan:
                if t["iterations"] >= self.cfg.max_review_iterations:
                    self.fallback(t, "review_limit")
                    return compact(t)
                t["iterations"] += 1
            else:
                t["phase"] = "task"
                t["plan_review"] = notes
            t.update(
                feedback=notes, tested=None, approval=None, cursor=0, reviewed=None
            )
            move(t, "QUEUED")
            self.save(t)
        self.start(i)
        return compact(t)

    async def takeover(self, i, command=None):
        with self.lock(i):
            t = self.task(i)
            require(
                t["owner"] == "codex"
                and t["status"] in {"FAILED", "CHANGES_REQUESTED", "REVIEW_PENDING"},
                "ownership",
            )
            a, b = await self.prepare(t)
            if t["phase"] != "task":
                require(not command, "continue read-only tasks and SAFE plans in Codex")
                return self.report(t)
            if t["status"] == "FAILED":
                move(t, "CHANGES_REQUESTED", "Codex takeover")
                self.save(t)
            output = {}
            if command:
                require(
                    t["reviewed"] == t["result_revision"] or a == b,
                    "read partial diff first",
                )
                require(
                    len(command) <= 32768
                    and not SENSITIVE_PATTERN.search(command.encode()),
                    "invalid command",
                )
                with self.slot(t["mode"], t):
                    new, _, output = await runtime.offline(
                        routing.execution(self, t), b, command=command
                    )
                self.scope(t, a, new)
                self.checkpoint(t, new)
                b = new
            if a != b and t["status"] == "CHANGES_REQUESTED":
                move(t, "REVIEW_PENDING")
            self.save(t)
            return {**self.report(t), "untrusted_result": output}

    async def refresh(self, i):
        # A parallel task landed first. Create a new candidate only when every
        # touched path still has the same preimage. Never carry approvals over.
        with self.lock(i):
            t = self.task(i)
            p = self.project(t["project"])
            require(
                t["status"] == "REVIEW_PENDING" and t["phase"] == "task",
                "pending implementation only",
            )
            old, result = self.data(t)
            head = trees.head(p.root)
            require(
                trees.branch(p.root) == t["branch"] and head != t["base_revision"],
                "same branch, new head required",
            )
            trees.git(p.root, "merge-base", "--is-ancestor", t["base_revision"], head)
            current = await asyncio.to_thread(trees.snapshot, p, head, self.cfg.bound)
            candidate = current.copy()
            for path in trees.changed(old, result):
                require(
                    current.get(path) == old.get(path), "overlap, fresh task required"
                )
                if path in result:
                    candidate[path] = result[path]
                else:
                    candidate.pop(path, None)
            trees.validate(candidate, self.cfg.bound, p.exclude)
            self.scope(t, current, candidate)
            move(t, "CHANGES_REQUESTED", "new base, repeat review")
            t.update(
                base_revision=head,
                base_hash=trees.digest(current),
                confirmed=None,
                sid=None,
            )
            write(self.folder(i) / (head + ".base"), trees.pack(current))
            t["base_file"] = head + ".base"
            move(t, "REVIEW_PENDING", "recheck candidate")
            self.checkpoint(t, candidate)
            return compact(t)

    def approve(self, i, revision, review):
        with self.lock(i):
            t = self.task(i)
            require(
                t["status"] == "REVIEW_PENDING" and t["phase"] == "task",
                "implementation review required",
            )
            a, b = self.data(t)
            self.scope(t, a, b)
            require(
                a != b
                and revision
                == t["result_revision"]
                == t.get("reviewed")
                == t.get("tested"),
                "complete diff and passing independent tests required",
            )
            require(
                t["tests"][-1]["command"] == self.project(t["project"]).test,
                "test policy changed",
            )
            require(
                10 <= len(review) <= 1000 and clean(review, 1000) == review,
                "review rationale required",
            )
            guard = routing.gate(self, t)
            require(t.get("tested_policy") == guard, "rerun checks for current policy")
            t["approved_policy"] = guard
            move(t, "APPROVED", review)
            t.update(approval=revision, confirmed=None)
            return compact(self.save(t))

    def reject(self, i, reason):
        with self.lock(i):
            t = self.task(i)
            move(t, "REJECTED", clean(reason, 500))
            t["approval"] = None
            return compact(self.save(t))

    def apply(self, i, revision, rollback=False):
        with self.lock(i):
            t = self.task(i)
            p = self.project(t["project"])
            with self.lock("repo-" + t["project"]):
                require(
                    t["status"] == ("APPLIED" if rollback else "APPROVED"),
                    "no valid approval",
                )
                a, b = self.data(t)
                self.scope(t, a, b)
                require(
                    revision == t["approval"] == t["tested"] == trees.digest(b),
                    "no valid approval",
                )
                require(t["tests"][-1]["command"] == p.test, "test policy changed")
                if rollback:
                    require(not t.get("rollback"), "already rolled back")
                    t["rollback"] = trees.integrate(
                        p,
                        t["commit"],
                        t["branch"],
                        b,
                        a,
                        self.cfg.bound,
                        "Revert reviewed " + i,
                    )
                    return compact(self.save(t)) | {"rollback": t["rollback"]}
                guard = routing.gate(self, t)
                if guard != t.get("approved_policy"):
                    move(t, "REVIEW_PENDING", "profile changed")
                    t.update(
                        approval=None,
                        confirmed=None,
                        tested=None,
                        reviewed=None,
                        cursor=0,
                    )
                    self.save(t)
                    raise ValueError("review policy changed")
                require(
                    not guard["confirm"] or t.get("confirmed") == revision,
                    "local user confirmation required",
                )
                move(t, "APPLYING")
                self.save(t)

                def pending(oid):
                    t["pending_commit"] = oid
                    self.save(t)

                try:
                    t["commit"] = trees.integrate(
                        p,
                        t["base_revision"],
                        t["branch"],
                        a,
                        b,
                        self.cfg.bound,
                        "Reviewed " + i,
                        pending,
                    )
                except Exception:
                    if (
                        t.get("pending_commit")
                        and trees.head(p.root) == t["pending_commit"]
                    ):
                        self.fallback(t, "verify_checkout_manually")
                        raise ValueError(
                            "HEAD advanced, inspect checkout before further actions"
                        ) from None
                    move(t, "REVIEW_PENDING", "integration stopped")
                    t.update(
                        approval=None,
                        confirmed=None,
                        tested=None,
                        reviewed=None,
                        cursor=0,
                    )
                    self.save(t)
                    raise
                move(t, "APPLIED")
                return compact(self.save(t))

    def cleanup(self, i):
        with self.lock(i):
            t = self.task(i)
            require(t["status"] in FINAL | {"COMPLETED"}, "active review")
            require(
                time.time() - t["updated"] >= 86400 * self.cfg.workspace_retention,
                "retention",
            )
            require(
                t["status"] != "FAILED" or not t.get("result_revision"),
                "reject partial work first",
            )
            shutil.rmtree(self.folder(i))
            t.update(
                cleaned=True,
                task="",
                criteria=[],
                summary="",
                claims={},
                feedback="",
                plan="",
            )
            return compact(self.save(t))
