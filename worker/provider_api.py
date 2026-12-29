"""Management is available only through the paired control plane and local terminal."""

import asyncio
import sqlite3

from fastapi import HTTPException, Request
from pydantic import Field

from . import (
    adapters,
    delivery,
    profiles,
    providers,
    runtime,
    strata_lease,
    strata_mode,
    usage,
)
from .engine import Job
from .events import public
from .policy import Strict, require
from .store import WriterBusy, immediate_writer


class Action(Strict):
    action: str
    expected_revision: str | None = None
    expected_updated: float | None = None
    provider: profiles.Name = "auto"
    value: int | None = None
    role: profiles.Name = "developer"
    chain: list[profiles.Name] = Field(default_factory=list, max_length=32)
    project: str = ""
    priority: int = Field(default=0, ge=-5, le=5)
    script_name: str | None = None
    task: str = ""
    criteria: list[str] = Field(default_factory=list)
    paths: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    kind: str = "task"
    risk: str = "normal"
    complexity: str = "normal"
    task_id: str = ""
    request_id: str | None = None
    notes: str = ""
    local_only: bool = False


def snapshot(e, pid=None, include_jobs=True):
    r = e.providers
    jobs = [j for j in e.all() if pid is None or pid == j["project"]]
    result = []
    lead = r.lead()
    for key, a in r.adapters.items():
        state = r.options(key)
        pool = r.pool(a)
        health = a.probe(e.cfg)
        quota, windows = r.quota(a)
        attempts = [
            attempt
            for j in jobs
            for attempt in j.get("attempts", [])
            if attempt["provider"] == key
        ]
        running = [j for j in jobs if j["owner"] == key and j["status"] == "RUNNING"]
        result.append(
            dict(
                id=key,
                name=a.name,
                adapter=type(a).__name__,
                billing=a.billing,
                models=a.models(e.cfg),
                capabilities=sorted(a.capabilities),
                roles=a.roles,
                **(
                    {
                        "auto_diagnostics": r.read("p100/automatic").get("enabled")
                        is True
                    }
                    if key == "p100"
                    else {}
                ),
                pool=a.pool,
                breaker=pool["state"],
                reason=providers.ERRORS.get(pool["reason"], pool["reason"]),
                next_probe=pool["next"] or None,
                auth=(
                    "AUTH_REQUIRED"
                    if pool["reason"] == "auth"
                    or (key == "strata" and a.health == "AUTH_REQUIRED")
                    else "OBSERVED"
                    if state.get("last_success")
                    else health
                ),
                health=health if pool["state"] == "CLOSED" else pool["state"],
                active=len(running)
                + int(
                    bool(getattr(a, "consulting", None))
                    and (not pid or a.consulting == pid)
                ),
                active_sessions=sum(bool(j.get("sid")) for j in running),
                delivery_counts=delivery.counts(attempts),
                completed=sum(
                    bool(x.get("end")) and x.get("failed") == False for x in attempts
                ),
                failed=sum(bool(x.get("failed")) for x in attempts),
                quota=f"{quota}%" if quota is not None else "UNKNOWN",
                windows=windows,
                **(
                    {
                        "metrics": a.metrics,
                        "queued": sum(
                            j.get("provider") == "strata"
                            and j["status"] in {"QUEUED", providers.WAIT}
                            and not delivery.ambiguous(j)
                            for j in jobs
                        ),
                    }
                    if key == "strata"
                    else {}
                ),
                **({"last_success": None, "last_failure": None} | state),
            )
        )
    roles = [role for role in adapters.ROLES if role != "integration_authority"]
    rows = []
    for j in jobs[:200] if include_jobs else []:
        if j.get("cleaned"):
            continue
        rows.append(
            {
                "task_id": j["task_id"],
                "project": j["project"],
                "role": j.get("role", "developer"),
                "owner": j["owner"],
                "status": j["status"],
                "phase": j["phase"],
                "task": public(j["task"]),
                "criteria": list(map(public, j["criteria"])),
                "summary": public(j.get("summary", "")),
                "plan": public(j.get("plan") or "", 1600),
                "updated": j["updated"],
                "test_configured": bool(
                    e.cfg.allowed_projects.get(j["project"])
                    and e.cfg.allowed_projects[j["project"]].test
                ),
                "advisory": bool(j.get("advisory")),
                "tested": j.get("tested"),
                "reviewed": j.get("reviewed"),
                "operator_ack": j.get("operator_ack"),
                "script_name": j.get("script_name"),
                "strata_route": j.get("strata_route"),
                "partial_snapshot": bool(j.get("script_name") or j.get("omitted")),
                "folder_scope": (j.get("paths") or ["."])
                if j.get("shared_scope")
                else None,
                "omitted_links": list(j.get("omitted", {}).values()).count("link"),
                "omitted_sensitive": list(j.get("omitted", {}).values()).count(
                    "sensitive"
                ),
                "reason": j.get("reason"),
                "revision": j.get("result_revision"),
                "base_revision": j["base_revision"],
                "rollback": j.get("rollback"),
                "pending_rollback": j.get("pending_rollback"),
                "changed": list(map(public, j.get("changed", []))),
                **delivery.status(j),
                "attempts": [usage.attempt_view(x) for x in j.get("attempts", [])],
                "reviewer": j.get("decision", {}).get("reviewer"),
                "tests": [{"exit": x["exit"]} for x in j["tests"][-3:]],
                "approval": j.get("approval"),
                "requires_confirmation": bool(
                    j.get("approved_policy", {}).get("confirm")
                ),
            }
        )
    return {
        "lead": lead,
        "preferred_lead": r.read("lead").get("preferred", "codex"),
        "providers": result,
        "roles": roles,
        "chains": {
            role: r.read("chains").get(
                role, [a.id for a in r.adapters.values() if role in a.roles]
            )
            for role in roles
        },
        "jobs": rows,
    }


async def perform(e, x, *, authorize=None):
    r = e.providers
    action = x.action
    out = {"ok": True, "message": "OK"}
    key = x.provider
    if action == "submit":
        require(
            x.request_id
            and x.task.strip()
            and x.criteria
            and all(c.strip() for c in x.criteria),
            "criteria and request id required",
        )
        j = Job.model_validate(
            x.model_dump(
                exclude={
                    "action",
                    "value",
                    "chain",
                    "task_id",
                    "notes",
                    "expected_revision",
                    "expected_updated",
                }
            )
        )
        if x.kind == "task":
            j.mode = "SAFE"
        if j.provider == "strata" or (
            j.provider == "auto"
            and j.complexity == "small"
            and j.kind in ("analyze", "research")
        ):
            from . import strata

            await strata.refresh(e)
        t = e.submit(j, allow_local_routing=True)
        out.update(task_id=t["task_id"], message=t["status"])
    elif action in ("cancel", "test", "feedback", "accept_plan"):
        t = e.task(x.task_id)
        if action == "cancel":
            e.cancel(x.task_id)
        elif action == "test":
            ctx = runtime.job_context.set((e, x.task_id))
            try:
                result = await e.test(x.task_id, authorize=authorize)
            finally:
                runtime.job_context.reset(ctx)
            # A test doesn't select a lead. The durable event is already
            # committed, only notify provider views that display test results.
            e.event.set()
            await e.notify_test(
                "PROVIDER_CHANGED",
                source="control",
                payload={"action": action, "provider": key},
            )
            if authorize:
                authorize()
            current = e.task(x.task_id)
            require(
                not e.archived(current["project"])
                and current["result_revision"] == result["revision"],
                "test scope changed",
            )
            return out | {"message": "exit " + str(result["exit"])}
        else:
            require(x.notes.strip() or action == "accept_plan", "review notes required")
            e.feedback(
                x.task_id,
                x.notes or "Plan reviewed by operator",
                plan=action == "accept_plan",
            )
    elif action == "chain":
        require(
            x.role in adapters.ROLES
            and x.role != "integration_authority"
            and len(set(x.chain)) == len(x.chain)
            and all(k in r.adapters and x.role in r.adapters[k].roles for k in x.chain),
            "invalid role assignment",
        )
        r.save("chains", **{x.role: x.chain})
    else:
        require(key in r.adapters, "unknown provider")
        a = r.adapters[key]
        from . import strata_lease

        active = (
            (key == "strata" and strata_lease.blocked(e))
            or bool(getattr(a, "consulting", None))
            or any(j["owner"] == key and j["status"] == "RUNNING" for j in e.all())
        )
        state = "provider/" + key
        if action == "auth":
            out.update(message=a.auth())
        elif action == "probe":
            if key == "p100":
                await a.status()
            if key == "strata":
                from . import strata

                await strata.refresh(e, force=True)
            out.update(
                message="AUTH_REQUIRED"
                if key == "strata" and a.health == "AUTH_REQUIRED"
                else a.probe(e.cfg)
            )
        elif action == "enable":
            require(
                a.supported and a.billing in ("local", "subscription"), "UNSUPPORTED"
            )
            require(key != "p100" or a.probe(e.cfg) == "READY", "P100 guard not ready")
            r.save(state, enabled=True, paused=False, draining=False)
        elif action == "disable":
            require(not active, "drain first")
            r.save(state, enabled=False, draining=False)
        elif action == "drain":
            r.save(state, draining=active, enabled=active)
        elif action in ("pause", "resume"):
            r.save(state, paused=action == "pause")
        elif action == "lead":
            require(
                "lead" in a.roles
                and a.quality >= 2
                and r.usable(a)
                and key in r.read("chains").get("lead", r.adapters),
                "lead unavailable",
            )
            r.save("lead", preferred=key, active=None)
        elif action in ("priority", "limit"):
            require(
                x.value is not None
                and (-5 <= x.value <= 5 if action == "priority" else 1 <= x.value <= 8),
                "invalid limit",
            )
            require(
                key not in ("strata", "p100") or action != "limit" or x.value == 1,
                "single slot",
            )
            r.save(state, **{action: x.value})
        else:
            raise ValueError("unknown control")
    r.lead()
    e.emit(
        "PROVIDER_CHANGED",
        source="control",
        payload={"action": action, "provider": key},
    )
    e.event.set()
    return out


def mount(app, e, auth, config):
    @app.post("/api/providers/strata/mode", status_code=202)
    async def change_mode(r: Request, x: strata_mode.Change):
        auth.check(r, True)
        config()
        try:
            a = e.providers.adapters.get("strata")
            require(
                a
                and a.node
                and e.cfg.strata.enabled
                and e.providers.options("strata")["enabled"],
                "controller unavailable",
            )
            return a.node.submit(x)
        except strata_mode.StorageUnavailable as exc:
            raise HTTPException(503, "mode storage unavailable") from exc
        except (ValueError, OSError) as exc:
            with strata_lease.defer_write(e), immediate_writer(e):
                e.emit(
                    "STRATA_MODE_REFUSED",
                    source="control",
                    payload={"mode": x.mode, "operation_id": x.operation_id},
                )
            raise HTTPException(409, "mode request refused") from exc

    rating_slots = asyncio.Semaphore(2)

    @app.get("/api/providers/ratings/{pid}")
    async def ratings(pid: str, r: Request):
        from . import monitor_history, routing_scope

        def access():
            if auth.check(r)["role"] != "control":
                raise HTTPException(403, "control required")
            config()
            e.assert_current()
            return routing_scope.permissions(e, pid)

        try:
            async with rating_slots:
                before = access()
                result = await monitor_history.offload(
                    routing_scope.report, e.cfg, pid, before
                )
                require(access() == before, "changed permission")
                return result
        except (
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
            KeyError,
            OSError,
            sqlite3.Error,
            OverflowError,
            RecursionError,
            IndexError,
        ):
            raise HTTPException(409, "Unavailable ratings") from None

    @app.get("/api/providers")
    async def get(r: Request):
        auth.check(r)
        config()
        return snapshot(e)

    @app.post("/api/providers")
    async def control(r: Request, x: Action):
        auth.check(r, True)
        config()
        try:
            if x.action in ("accept_plan", "feedback", "test"):
                item = e.task(x.task_id)
                require(
                    x.expected_revision
                    and x.expected_revision == item.get("result_revision")
                    and x.expected_updated == item["updated"],
                    "stale task",
                )

            def authorize():
                auth.check(r, True)
                config()

            return await perform(e, x, authorize=authorize)
        except (WriterBusy, runtime.Failure) as exc:
            raise HTTPException(503, "operation not confirmed") from exc
        except (ValueError, KeyError, OSError) as exc:
            try:
                with immediate_writer(e):
                    e.emit(
                        "POLICY_WARNING",
                        source="control",
                        level="warning",
                        payload={"action": "provider_request"},
                    )
            except WriterBusy:
                raise HTTPException(503, "database busy") from None
            raise HTTPException(409, "request refused") from exc
