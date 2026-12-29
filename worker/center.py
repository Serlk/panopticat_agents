"""Loopback-only monitoring and a narrow, authenticated control plane."""

import asyncio
import copy
import json
import os
import secrets
import time
from pathlib import Path
from typing import Literal

import psutil
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from . import (
    board,
    cloud,
    delivery,
    desktop_only,
    discovery,
    evidence,
    game_api,
    limits,
    monitor_history,
    profile_api,
    profiles,
    retained_analysis,
    semantic_preflight,
    strata_access,
    supervision,
    task_outputs,
    trees,
)
from . import usage as worker_usage
from .admin import identity
from .engine import Job, compact
from .events import public, tag
from .policy import Strict, load, require

HOST = "127.0.0.1:8765"
ORIGIN = "http://" + HOST
COOKIE = "pc_session"


class Acknowledgement(Strict):
    project: str = Field(min_length=1, max_length=128)
    expected_revision: str = Field(pattern="^[0-9a-f]{64}$")
    expected_updated: float
    proposal_only: bool


class Action(Strict):
    action: Literal[
        "operator_rating",
        "project_pause",
        "card_create",
        "card_update",
        "card_dispatch",
        "card_launch",
        "rescan",
        "paused",
        "pause_kimi",
        "force_codex",
        "parallel",
        "mode",
        "cancel",
        "retry",
        "priority",
        "archive",
        "project",
        "logout",
        "codex_limits",
        "kimi_limits",
        "kimi_snapshot",
    ]
    id: str = Field(default="", max_length=64)
    result_stamp: str = Field(default="", max_length=64)
    value: bool | int | str | None = None
    request_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
    windows: list[limits.ManualWindow] | None = Field(default=None, max_length=3)
    card: board.Card | None = None
    version: int = Field(default=0, ge=0)
    description: str = Field(default="", max_length=500)
    goals: str = Field(default="", max_length=500)
    stage: str = Field(default="", max_length=60)
    milestones: list[str] = Field(default_factory=list, max_length=20)


class Access:
    def __init__(self):
        self.sessions = {}
        self.desktop_cookie = None
        self.generation = secrets.token_hex(16)

    def desktop_session(self):
        # Same-user socket only. Never accept a browser-supplied cookie or role.
        self.desktop_generation()
        if self.sessions.get(self.desktop_cookie, {}).get("expires", 0) <= time.time():
            cookie = self.new()
            self.sessions[cookie].update(
                role="control", code="", expires=time.time() + 43200
            )
            self.desktop_cookie = cookie
        return {"version": 1, "cookie": self.desktop_cookie}

    def desktop_generation(self):
        if (
            self.desktop_cookie
            and self.sessions.get(self.desktop_cookie, {}).get("expires", 0)
            <= time.time()
        ):
            self.desktop_cookie = None
            self.generation = secrets.token_hex(16)
        return self.generation

    def new(self):
        now = time.time()
        self.sessions = {k: v for k, v in self.sessions.items() if v["expires"] > now}
        if len(self.sessions) >= 64:
            raise HTTPException(429)
        cookie = secrets.token_urlsafe(32)
        self.sessions[cookie] = {
            "role": "pending",
            "monitor_key": secrets.token_bytes(32),
            "code": secrets.token_hex(5),
            "expires": now + 180,
            "csrf": secrets.token_urlsafe(24),
        }
        return cookie

    def pair(self, args):
        require(args["role"] in ("read", "control"), "role")
        for value in self.sessions.values():
            if (
                value["role"] == "pending"
                and value["expires"] > time.time()
                and secrets.compare_digest(value["code"], args["code"])
            ):
                value.update(
                    role=args["role"], expires=time.time() + 3600 * 12, code=""
                )
                return True
        raise ValueError("invalid code")

    def check(self, r, write=False):
        entry = self.sessions.get(r.cookies.get(COOKIE))
        if not entry or entry["expires"] < time.time() or entry["role"] == "pending":
            raise HTTPException(401)
        if write and (
            entry["role"] != "control"
            or not secrets.compare_digest(r.headers.get("x-csrf", ""), entry["csrf"])
        ):
            raise HTTPException(403)
        return entry


def snapshot_issue(root, head):
    # Display-only hint. Dispatch still verifies the actual object in isolation.
    git = root / ".git"
    try:
        if (
            head == "UNKNOWN"
            and root.resolve(strict=True) == root
            and not git.is_symlink()
            and git.is_dir()
        ):
            if not (git / "HEAD").is_file() or not (git / "objects").is_dir():
                return "INCOMPLETE_GIT"
            return "HEAD_UNAVAILABLE"
    except (OSError, RuntimeError):
        return "INVALID_ROOT"
    return ""


def projects(records, cfg):
    data = []
    for row in records:
        pid = row["id"]
        root = Path(row["root"])
        branch, head = discovery.metadata(root)
        p = cfg.allowed_projects.get(pid)
        try:
            allowed = bool(
                p
                and p.root == root
                and (not p.identity or p.identity == identity(root))
            )
        except (ValueError, OSError, RuntimeError):
            allowed = False
        data.append(
            dict(
                id=pid,
                **json.loads(row["info"]),
                root=public(root),
                evidence=evidence.inspect(root),
                branch=public(branch),
                revision=head,
                folder_candidate=not os.path.lexists(root / ".git") and not p,
                strata_reason=snapshot_issue(root, head),
                archived=bool(row["archived"]),
                allowed=allowed,
                providers=p.providers if allowed else [],
                safe=bool(p and p.safe_only),
            )
        )
    return data


def perform(e, a):
    key = a.action
    v = a.value
    if key == "operator_rating":
        supervision.rate(e, a.id, a.result_stamp, v)
    elif key == "project_pause":
        require(type(v) is bool and not e.archived(a.id), "project pause")
        profile_api.stage(
            e, a.id, "PAUSED" if v else "ACTIVE_DEVELOPMENT", a.version, "web"
        )
    elif key in ("card_create", "card_update"):
        board.edit(e, a)
    elif key == "card_launch":
        board.launch(e, a)
    elif key == "card_dispatch":
        board.dispatch(e, a)
    elif key in {"paused", "pause_kimi", "force_codex", "mode", "parallel"}:
        control = e.options()
        if key == "mode":
            require(v in ("SAFE", "BALANCED", "AGGRESSIVE"), "mode")
        elif key == "parallel":
            require(type(v) is int and 1 <= v <= e.cfg.max_parallel_tasks, "capacity")
        else:
            require(type(v) is bool, "boolean required")
        control[key] = v
        e.db.execute("UPDATE options SET config=? WHERE id=1", (json.dumps(control),))
        e.event.set()
    elif key in ("archive", "project"):
        row = e.db.execute("SELECT info FROM registry WHERE id=?", (a.id,)).fetchone()
        require(row, "project")
        if key == "archive":
            require(type(v) is bool, "boolean required")
            profile_api.stage(
                e, a.id, "ARCHIVED" if v else "ACTIVE_DEVELOPMENT", a.version, "web"
            )
        else:
            info = json.loads(row[0])
            n, profile = profiles.stored(e, a.id)
            require(n == a.version, "profile changed")
            if a.stage in profiles.Stage.__args__:
                profile.lifecycle_stage = a.stage
            profile.milestones = [public(item)[:100] for item in a.milestones]
            profiles.change(
                e, a.id, profiles.dump(profile), n, commit=True, actor="web"
            )
            info.update(
                description=public(a.description),
                goals=public(a.goals),
                stage=profile.lifecycle_stage,
                milestones=[public(item)[:100] for item in a.milestones],
            )
            e.db.execute(
                "UPDATE registry SET info=? WHERE id=?", (json.dumps(info), a.id)
            )
    elif key == "cancel":
        e.cancel(a.id)
    elif key == "priority":
        e.task(a.id)
        with e.lock(a.id):
            t = e.task(a.id)
            require(
                t["status"] == "QUEUED" and type(v) is int and -5 <= v <= 5,
                "only queued",
            )
            t["priority"] = v
            e.save(t)
            e.event.set()
    elif key == "retry":
        e.task(a.id)
        with e.lock(a.id):
            t = e.task(a.id)
            require(
                t["status"] in ("FAILED", "CANCELLED")
                and not delivery.ambiguous(t)
                and e.providers.stopped(t)
                and t.get("base_hash") == t.get("result_revision")
                and not t.get("retry_id")
                and (
                    t.get("provider") == "strata"
                    or e.availability()["state"] == "CLOSED"
                ),
                "preserve partial work",
            )
            require(
                (
                    strata_access.revision(e.task_project(t))[0]
                    if t.get("provider") == "strata"
                    else trees.pinned(e.task_project(t))[0]
                )
                == t["base_revision"],
                "base changed",
            )
            job = Job(
                **{k: t[k] for k in Job.model_fields if k in t and k != "request_id"}
            )
            require(
                not t.get("triage")
                and not t.get("advisory")
                and not t.get("order_digest"),
                "controlled background task",
            )
            e.submit(
                job,
                retry_of=t,
                coord_owner=t.get("coord_owner"),
                read_contract=t.get("read_contract"),
                shared_scope=t.get("shared_scope", False),
                allow_local_routing=bool(job.script_name),
                chat_ref=t.get("chat_ref"),
            )
    else:
        raise ValueError("not allowed")


def view(t, cfg=None):
    return {
        **{k: v for k, v in compact(t).items() if k != "inspection"},
        **(
            {
                "result_stamp": supervision.stamp(t),
                "rating": supervision.rating(t),
                "assessment": supervision.assessment(t),
            }
            if supervision.assessable(t)
            else {}
        ),
        "summary": public(t.get("summary", ""))[:300],
        "title": public(t["task"])[:160],
        "model": t["model"],
        "session": tag(t.get("sid")),
        "kind": t["kind"],
        "plan": public(t.get("plan") or "", 1600) if t["phase"] == "plan" else "",
        "test_configured": bool(
            cfg
            and cfg.allowed_projects.get(t["project"])
            and cfg.allowed_projects[t["project"]].test
        ),
        "advisory": bool(t.get("advisory")),
        "created": t["created"],
        "updated": t["updated"],
        "history": [h[:2] for h in t["history"]],
        "attempts": [worker_usage.attempt_view(x) for x in t.get("attempts", [])[-12:]],
        "tests": [{"exit": x["exit"], "at": x["at"]} for x in t["tests"]],
        "priority": t.get("priority", 0),
        "artifacts": t.get("artifact_count", 0),
        "operator_ack": t.get("operator_ack"),
        "script_name": t.get("script_name"),
        "strata_route": t.get("strata_route"),
        "partial_snapshot": bool(t.get("script_name") or t.get("omitted")),
        "origin_turn": "turn-" + t["chat_ref"][5:] if t.get("chat_ref") else None,
        "folder_scope": (t.get("paths") or ["."]) if t.get("shared_scope") else None,
        "omitted_links": list(t.get("omitted", {}).values()).count("link"),
        "omitted_sensitive": list(t.get("omitted", {}).values()).count("sensitive"),
        "inBytes": t["input_bytes"],
        "outBytes": t["output_bytes"],
        "reviewed": t.get("reviewed"),
        "changed": [public(f) for f in t.get("changed", [])],
        "retry": t.get("retry_id"),
        "milestone": t.get("milestone"),
        "module": t.get("module"),
        "category": t.get("category"),
        "routing_reason": t.get("reason") or t.get("profile", {}).get("reason"),
        "profile_version": t.get("profile", {}).get("version"),
    }


def unit_metrics(rows, previous):
    uid = os.getuid()
    base = Path(
        f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice"
    )
    result = []
    samples = {}
    for row in rows:
        unit = row["unit"]
        item = {"task": row["task"], "started": row["started"]}
        result.append(item)
        if not unit.startswith("kimi-worker-") or "/" in unit:
            continue
        try:
            path = base / unit
            current = int((path / "memory.current").read_text())
            usage = int(
                dict(
                    line.split()
                    for line in (path / "cpu.stat").read_text().splitlines()
                )["usage_usec"]
            )
            now = time.monotonic()
            item["ram"] = current
            if unit in previous:
                at, old = previous[unit]
                item["cpu"] = round((usage - old) / max(0.001, now - at) / 10000, 1)
            samples[unit] = (now, usage)
        except (ValueError, OSError, KeyError):
            pass
    previous.update(samples)
    for name in set(previous) - set(samples):
        previous.pop(name, None)
    return result


def strata_status(e, *, include_jobs=True):
    a = e.providers.adapters.get("strata")
    if a is None:
        return None
    opts = e.providers.options("strata")
    state = e.providers.pool(a)
    health = (
        "DISABLED"
        if not opts["enabled"]
        else "PAUSED"
        if opts["paused"] or opts["draining"]
        else "AUTH_REQUIRED"
        if a.health == "AUTH_REQUIRED" or state["reason"] == "auth"
        else state["state"]
        if state["state"] != "CLOSED"
        else a.probe(e.cfg)
    )
    active, queued = monitor_history.strata_counts(e.all()) if include_jobs else (0, 0)
    return {
        "health": health,
        "active": int(bool(getattr(a, "consulting", None))) + active,
        "queued": queued,
        "metrics": a.metrics if not a.node or not a.node.reason() else {},
        "node": a.node.projection() if a.node else None,
    }


async def event_stream(e, request, entry, pos):
    """Use local insertions as hints. Still reconcile external writers every 2s."""
    while not await request.is_disconnected() and entry["expires"] > time.time():
        # Subscribe before reading to cover writes while the heartbeat is sent.
        wake = e.event_wake()
        rows = [] if e.db.in_transaction else e.events(pos)
        for row in rows:
            if entry["expires"] <= time.time():
                return
            pos = row["event_id"]
            if entry["role"] != "control" and row["event_type"].startswith("LAB_"):
                yield f"id: {pos}\n\n"
                continue
            yield f"id: {pos}\ndata: {json.dumps(row)}\n\n"
        if not rows:
            yield ": heartbeat\n\n"
            try:
                async with asyncio.timeout(2):
                    await wake.wait()
            except TimeoutError:
                pass


def app_for(e, frontend=None, live=False):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    auth = Access()
    native = desktop_only.enabled()
    e.pair = desktop_only.deny_pair if native else auth.pair
    e.desktop_session = auth.desktop_session
    e.desktop_generation = auth.desktop_generation
    refresh = monitor_history.Refresh(e.root)
    previous = {}

    @app.middleware("http")
    async def guard(r, call_next):
        h = r.headers
        if (
            h.get("host") != HOST
            or h.get("origin", ORIGIN) != ORIGIN
            or h.get("sec-fetch-site", "none") not in ("same-origin", "none")
        ):
            return Response(status_code=403)
        if r.method not in ("GET", "POST", "HEAD"):
            return Response(status_code=405)
        if r.method == "POST":
            if h.get("origin") != ORIGIN or h.get("content-type") != "application/json":
                return Response(status_code=403)
            if (
                "transfer-encoding" in h
                or not h.get("content-length", "").isdigit()
                or int(h["content-length"]) > 8192
            ):
                return Response(status_code=413)
            if len(await r.body()) > 8192:
                return Response(status_code=413)
        response = desktop_only.guard(r, auth, COOKIE) if native else None
        if response is None:
            response = await call_next(r)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; font-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'; form-action 'none'",
            }
        )
        return response

    @app.exception_handler(Exception)
    async def fail(r, exc):
        return JSONResponse({"error": "operation refused"}, status_code=409)

    @app.get("/health")
    async def health():
        beat = e.daemon_beat
        now = time.monotonic()
        if live and (
            not beat or not 0 <= now - beat[1] <= 15 or not 0 <= now - beat[2] <= 15
        ):
            raise HTTPException(503)
        return {"ok": True}

    @app.post("/api/session")
    async def session(r: Request, response: Response):
        cookie = r.cookies.get(COOKIE)
        entry = auth.sessions.get(cookie)
        if not entry or entry["expires"] < time.time():
            if native:
                raise HTTPException(403)
            cookie = auth.new()
            entry = auth.sessions[cookie]
            response.set_cookie(
                COOKIE,
                cookie,
                httponly=True,
                samesite="strict",
                max_age=43200,
                path="/api",
            )
        return {
            "role": entry["role"],
            "code": entry["code"],
            "csrf": entry["csrf"] if entry["role"] == "control" else None,
        }

    @app.get("/api/monitor")
    async def dashboard(r: Request):
        auth.check(r)
        async with refresh.admit():
            viewer = auth.check(r)
            current_config()
            cfg = e.cfg.model_copy(deep=True)
            generation = refresh.generation
            for pid, p in cfg.allowed_projects.items():
                try:
                    e.register(p.root, pid)
                except (ValueError, OSError):
                    pass
            records = monitor_history.records(e.db)
            metadata = await refresh.project_rows(records, cfg, projects)
            auth.check(r)
            pins = retained_analysis.Grants() if viewer["role"] == "control" else None
            live_fields = collect(metadata, pins)
            if viewer["role"] == "control":
                live_fields["draft_counts"] = handoffs.counts(e)
            if (
                viewer["role"] == "control"
                and cfg.agent_rag
                and cfg.mcp_embedding_policy != "standard"
            ):
                from . import mcp_embeddings

                live_fields["mcp_repeats"] = mcp_embeddings.report(
                    e, live_fields["projects"]
                )
            state = (
                getattr(e, "supervision_tick", None),
                getattr(e, "supervision_state", "starting"),
                getattr(e, "rag_state", "OBSERVING"),
                getattr(e, "rag_meter_error", False),
            )
            grants = semantic_preflight.permissions(e, live_fields["projects"])
            response = await monitor_history.offload(
                monitor_history.render,
                refresh.path,
                refresh.pin,
                cfg,
                state,
                viewer["role"] == "control",
                live_fields,
                view,
                (viewer["monitor_key"], r.headers["x-worker-snapshot"])
                if "x-worker-snapshot" in r.headers
                else None,
                pins,
                grants,
            )
            # Do not deliver a completed observation after logout or policy reload.
            auth.check(r)
            current_config()
            if (
                generation != refresh.generation
                or cfg != e.cfg
                or records != monitor_history.records(e.db)
                or grants != semantic_preflight.permissions(e, live_fields["projects"])
                or (pins is not None and not pins.current(e))
            ):
                raise HTTPException(409, "monitor changed")
            return response

    def collect(metadata, pins):
        units = list(e.db.execute("SELECT unit,task,started FROM units"))
        mem = psutil.virtual_memory()
        last = e.daemon_beat
        readings = limits.snapshots(e)
        listing = profile_api.list_projects(e, metadata, activity=False, history=pins)
        for item in listing:
            item["folder_index"] = bool(folder_index.granted(e, item["id"]))
            item["memory_allowed"] = bool(
                not item["archived"]
                and (
                    item["allowed"]
                    or item.get("cloud_reason") == "PROFILE_RESTRICTED"
                    or (item["folder_index"] and folder_index.available(e, item["id"]))
                )
            )
            item["strata_allowed"] = bool(
                not item["archived"] and e.providers.strata_allowed(item["id"])
            )
            if item["archived"]:
                item["strata_reason"] = "ARCHIVED"
            elif not item["strata_allowed"] and not item.get("strata_reason"):
                item["strata_reason"] = "NO_PROJECT_GRANT_OR_INVALID_ROOT"
            if item["id"] == "vehicledemo":
                state = game_api.flag(e)
                if state:
                    item["vehicledemo"] = state == "ok"
                    item["map_status"] = state
        return {
            "projects": listing,
            "strata": copy.deepcopy(strata_status(e, include_jobs=False)),
            "worker_limits": readings.get("codex_worker"),
            "codex_limits": readings.get("codex", {"at": 0, "windows": []}),
            "quota_refresh_seconds": e.cfg.quota_refresh_seconds,
            "kimi_snapshot": readings.get("kimi", {"at": 0, "windows": []}),
            "breaker": e.availability(),
            "controls": e.options(),
            "max": e.cfg.max_parallel_tasks,
            "mode": e.cfg.default_mode,
            "heart": last[0] if last else None,
            "units": unit_metrics(units, previous),
            "cpu": psutil.cpu_percent(),
            "ram": mem.percent,
            "mem_total": mem.total,
            "calls": dict(e.db.execute("SELECT name,n FROM counters")).get(
                "mcp_calls", 0
            ),
        }

    def current_config():
        if live:
            cfg = load()
            require(cfg.state == e.root, "state changed")
            e.cfg = cfg

    from . import (
        codex_memory,
        file_view,
        git_center,
        handoffs,
        memory,
        order,
        provider_api,
    )

    handoffs.mount(app, e, auth, current_config)
    codex_memory.mount(app, e, auth, current_config)

    file_view.mount(app, e, auth, current_config)
    memory.mount(app, e, auth, current_config)
    from . import folder_index, semantic

    folder_index.mount(app, e, auth, current_config, refresh)
    semantic.mount(app, e, auth, current_config)
    from . import vector_map

    vector_map.mount(app, e, auth, current_config)
    from . import lab_api

    lab_api.mount(app, e, auth, current_config)

    ready_limit = asyncio.Semaphore(2)

    @app.get("/api/readiness/{pid}")
    async def readiness(pid: str, r: Request):
        if auth.check(r)["role"] != "control":
            raise HTTPException(403, "control required")
        current_config()
        from .engine import failure_reason

        try:
            project = e.project(pid)
            require(not e.archived(pid), "archived")
            allowed = cloud.summary(e, pid, profiles.stored(e, pid)[1])["allowed"]
            require(allowed, "unavailable")
            limit = e.cfg.bound
        except (ValueError, KeyError, OSError):
            raise HTTPException(409, "Unavailable project") from None

        def inspect():
            skipped = {}
            result = {
                "level": "controlled",
                "allowed": True,
                "tests": bool(project.test),
                "partial": False,
                "proposal_only": not project.test,
                "links": 0,
                "sensitive": 0,
                "reason": None,
                "head": "",
                "policy_safe": True,
            }
            try:
                result["head"] = trees.pinned(project)[0]
                trees.snapshot(project, result["head"], limit, omitted=skipped)
                result.update(
                    links=list(skipped.values()).count("link"),
                    sensitive=list(skipped.values()).count("sensitive"),
                    partial=bool(skipped),
                    proposal_only=bool(skipped or not project.test),
                )
            except (ValueError, RuntimeError, OSError) as exc:
                result["reason"] = failure_reason(exc)
            return result

        async with ready_limit:
            return await asyncio.to_thread(inspect)

    from . import mcp_experiment, rag_reference

    rag_reference.mount(app, e, auth, current_config)
    mcp_experiment.mount(app, e, auth, current_config)
    order.mount(app, e, auth, current_config)

    provider_api.mount(app, e, auth, current_config)
    git_center.mount(app, e, auth, current_config)
    game_api.mount(app, e, auth, current_config)

    @app.get("/api/profiles/{pid}")
    async def get_profile(pid: str, r: Request, version: int | None = None):
        auth.check(r)
        current_config()
        return profile_api.detail(e, pid, version)

    @app.post("/api/profiles/{pid}")
    async def edit_profile(pid: str, a: profile_api.Edit, r: Request):
        auth.check(r, True)
        current_config()
        try:
            result = profile_api.edit(e, pid, a)
        except (OSError, ValueError, RuntimeError, KeyError):
            e.emit(
                "PROFILE_REFUSED",
                source="web",
                level="warning",
                payload={"action": a.action},
            )
            raise HTTPException(409, "invalid profile or version") from None
        refresh.invalidate()
        return result

    @app.get("/api/output/{i}")
    async def output(
        i: str, r: Request, index: int = -1, check: int | None = None, offset: int = 0
    ):
        auth.check(r)
        current_config()
        try:
            page = task_outputs.read(e, i, index, check=check, offset=offset)
            current_config()
            task_outputs.authorized(e, i)
        except (ValueError, OSError, TypeError, KeyError):
            raise HTTPException(404) from None
        auth.check(r)
        return page

    @app.post("/api/review/{i}/acknowledge")
    async def acknowledge(i: str, r: Request, x: Acknowledgement):
        auth.check(r, True)
        current_config()
        try:
            e.acknowledge(
                i,
                x.project,
                x.expected_revision,
                x.expected_updated,
                proposal_only=x.proposal_only,
            )
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(409, "review unavailable") from exc
        return {"ok": True}

    @app.get("/api/review/{i}")
    async def review(i: str, r: Request, offset: int = 0, revision: str | None = None):
        auth.check(r)
        if offset < 0:
            raise HTTPException(400)
        e.task(i)
        with e.lock(i):
            t = e.task(i)
            if revision and revision != t.get("result_revision"):
                raise HTTPException(409, "result changed")
            report = e.report(t)
            diff = ""
            if t.get("result_revision"):
                a, b = e.data(t)
                diff = "".join(trees.review(a, b))
            # Viewing a diff here never advances the Codex review cursor.
            return {
                "task": public(t["task"]),
                "criteria": [public(x) for x in t["criteria"]],
                "history": [[h[0], h[1], public(h[2])] for h in t["history"]],
                "claims": {k: public(v) for k, v in report["untrusted_claims"].items()},
                **(
                    {"p100_diagnostic": report["untrusted_p100_diagnostic"]}
                    if "untrusted_p100_diagnostic" in report
                    else {}
                ),
                "inspections": [
                    {
                        "at": entry["at"],
                        "provider": entry["provider"],
                        "end": entry.get("end"),
                        "selected": entry["inspection"]["selected"],
                        "skills_read": entry["inspection"]["skills_read"],
                        "prompt_skills": entry["inspection"].get("prompt_skills", []),
                        "files_read": [
                            public(name, 512)
                            for name in entry["inspection"]["files_read"]
                        ],
                        "static_read": entry["inspection"]["static_read"],
                    }
                    for entry in report.get("inspection_history", [])
                    if entry.get("inspection")
                ],
                "diff": public(diff[offset : offset + 1000]),
                "next": offset + 1000 if len(diff) > offset + 1000 else None,
                "tests": [
                    {k: x[k] for k in ("at", "exit", "revision")}
                    for x in t["tests"][-8:]
                ],
                "workspace": "task/" + i,
                "files": {
                    k: [public(f) for f in report.get("files_" + k, [])]
                    for k in ("created", "modified", "deleted")
                },
            }

    @app.get("/api/events")
    async def stream(r: Request, after: int = 0):
        entry = auth.check(r)
        start = int(r.headers.get("last-event-id", str(after)))

        return StreamingResponse(
            event_stream(e, r, entry, start), media_type="text/event-stream"
        )

    @app.post("/api/control")
    async def control(a: Action, r: Request):
        session = auth.check(r, a.action != "logout")
        try:
            if live and a.action.startswith("card_"):
                cfg = load()
                require(cfg.state == e.root, "state changed")
                e.cfg = cfg
            if a.action == "rescan":
                require(live, "disabled")
                await discovery.scan(e)
            elif a.action == "codex_limits":
                await limits.refresh(e)
            elif a.action == "kimi_limits":
                await limits.refresh_kimi(e)
            elif a.action == "kimi_snapshot":
                limits.manual(e, a.windows)
            elif a.action == "logout":
                if session is auth.sessions.get(auth.desktop_cookie):
                    auth.desktop_cookie = None
                    auth.generation = secrets.token_hex(16)
                session["expires"] = 0
            else:
                perform(e, a)
        except (ValueError, KeyError, OSError):
            e.emit(
                "CONTROL_REFUSED",
                source="web",
                level="warning",
                payload={"action": a.action},
            )
            raise HTTPException(409, "policy or task state prevents action") from None
        e.emit(
            "CONTROL_ACTION",
            source="web",
            payload={"action": a.action, "target": tag(a.id)},
        )
        refresh.invalidate()
        return {"ok": True}

    if frontend and frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="ui")
    return app
