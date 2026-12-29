"""Provider selection is part of Engine admission. Only the daemon can award leases."""

import json
import random
import time
import uuid

from . import adapters, context, delivery, limits, profiles, script_drafts
from .events import public
from .policy import require
from .store import move

ERRORS = {
    "context": "CONTEXT_LIMIT",
    "uncertain": "RESULT_UNKNOWN",
    "incomplete": "INCOMPLETE",
    "quota": "QUOTA_EXCEEDED",
    "rate_limit": "RATE_LIMITED",
    "auth": "AUTH_REQUIRED",
    "cli": "PROVIDER_UNAVAILABLE",
    "model": "MODEL_UNAVAILABLE",
    "tool": "TOOL_UNAVAILABLE",
    "capability": "CAPABILITY_UNSUPPORTED",
    "network": "NETWORK_ERROR",
    "lease_storage": "LEASE_STORAGE_BUSY",
    "sandbox": "SECURITY_BLOCKED",
    "timeout": "PROVIDER_UNAVAILABLE",
    "invalid_reply": "PROVIDER_UNAVAILABLE",
}
WAIT = "WAITING_FOR_PROVIDER"


def can_wake(t):
    return t.get("provider") == "strata" and not any(
        t.get(k) for k in ("triage", "advisory", "order_digest")
    )


def checkpoint(t):
    p = t.get("profile", {})
    return {
        "schema_version": 1,
        "project_id": t["project"],
        "task_id": t["task_id"],
        "requirements": public(t["task"]),
        "acceptance_criteria": [public(c) for c in t["criteria"]],
        "plan": public(t.get("plan") or ""),
        "completed_steps": [public(t["summary"])] if t.get("summary") else [],
        "remaining_steps": []
        if t["status"] in ("COMPLETED", "APPLIED")
        else list(map(public, t["criteria"])),
        "base_revision": t["base_revision"],
        "workspace_revision": t.get("result_revision"),
        "changed_files": list(map(public, t.get("changed", [])))[:100],
        "artifacts": t.get("artifact_count", 0),
        "test_results": [
            {k: x[k] for k in ("at", "exit", "revision")} for x in t["tests"][-3:]
        ],
        "review_findings": public(t.get("feedback") or ""),
        "known_issues": public(t.get("claims", {}).get("known_issues", "")),
        "unresolved_questions": t.get("questions", []),
        "required_capabilities": t.get("required_capabilities", []),
        "skills": list(context.selection(p, t.get("owner"))),
        "knowledge": p.get("knowledge", []),
        "execution_history": [
            {
                k: v
                for k, v in row.items()
                if k
                not in {
                    "inspection",
                    "skills_v1",
                    "delivery",
                    "assignment_event",
                    "kimi_diagnostic",
                    "environment_schema",
                    "execution_env",
                    "read_environment",
                    "request_model",
                    "request_count",
                }
            }
            for row in t.get("attempts", [])
        ],
    }


class Registry:
    def __init__(self, e, *, existing=False):
        self.e = e
        self.adapters = adapters.installed()
        if "strata" in self.adapters:
            self.adapters["strata"].engine = e
        if existing:
            return
        e.db.executescript("""
        CREATE TABLE IF NOT EXISTS dispatch_requests(project TEXT, request_id TEXT,task TEXT, signature TEXT, PRIMARY KEY(project,request_id));
        """)

    def register(self, a):
        require(
            isinstance(a, adapters.AgentProvider)
            and a.billing in ("local", "subscription")
            and a.id not in self.adapters
            and a.id not in {"auto", "human", "unassigned"},
            "untrusted adapter",
        )
        self.adapters[a.id] = a

    def read(self, key):
        row = self.e.db.execute(
            "SELECT body FROM provider_state WHERE id=?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else {}

    def save(self, key, **kwargs):
        self.e.db.execute(
            "INSERT OR REPLACE INTO provider_state VALUES(?,?)",
            (key, json.dumps(self.read(key) | kwargs)),
        )

    def options(self, pid):
        return {
            "enabled": pid in {"kimi", "codex"}
            or (pid == "strata" and self.e.cfg.strata.enabled),
            "paused": False,
            "draining": False,
            "priority": 0,
            "limit": 1 if pid in ("strata", "p100") else self.e.cfg.max_parallel_tasks,
        } | self.read("provider/" + pid)

    def pool(self, a):
        if a.pool == "kimi":
            return self.e.availability(persist=False)
        b = {
            "state": "CLOSED",
            "reason": "",
            "next": 0,
            "probe": "",
            "failures": 0,
        } | self.read("pool/" + a.pool)
        if b["state"] == "OPEN" and 0 < b["next"] <= time.time():
            b.update(state="HALF_OPEN")
        return b

    def quota(self, a):
        # A chat quota window cannot authorize or block a separate background login.
        key = "codex_worker" if a.pool == "codex" else a.pool
        snap = limits.snapshots(self.e).get(key, {})
        now = time.time()
        rows = [
            w
            for w in snap.get("windows", [])
            if not w.get("group")
            and (w.get("resetsAt") or snap.get("at", 0) + 300) > now
        ]
        percent = min(
            (max(0, w.get("remaining", 100 - w.get("usedPercent", 0))) for w in rows),
            default=None,
        )
        return percent, rows

    def usable(self, a, *, on_demand=False):
        settings = self.options(a.id)
        return self._eligible(a, settings, self.pool(a), on_demand)

    def strata_snapshot_ready(self):
        """Read cached Strata health without advancing its circuit breaker."""
        a = self.adapters["strata"]
        pool = {"state": "CLOSED", "probe": ""} | self.read("pool/" + a.pool)
        return self._eligible(a, self.options(a.id), pool, True)

    def _eligible(self, a, settings, b, on_demand, *, probe=True):
        return (
            a.supported
            and a.billing in {"local", "subscription"}
            and settings["enabled"]
            and not settings["paused"]
            and not settings["draining"]
            and b["state"] != "OPEN"
            and not b["probe"]
            and not any(
                attempt and attempt.refusal and attempt.refusal[0] == a.pool
                for _, _, attempt in getattr(self.e, "unsent", {}).values()
            )
            and self.quota(a)[0] != 0
            and (
                not probe
                or a.probe(self.e.cfg)
                in (
                    ("CONFIGURED", "ON_DEMAND")
                    if on_demand and a.id == "strata"
                    else ("CONFIGURED",)
                )
            )
        )

    def lead(self, *, persist=True):
        admin = self.read("lead")
        pref = admin.get("preferred", "codex")
        prev = admin.get("active")
        chain = self.read("chains").get("lead", list(self.adapters))
        for pid in dict.fromkeys([prev, pref, *chain]):
            if pid in chain and pid in self.adapters:
                a = self.adapters[pid]
                if "lead" in a.roles and a.quality >= 2 and self.usable(a):
                    break
        else:
            pid = None
        if persist and prev != pid:
            self.save("lead", active=pid)
            self.e.emit(
                "LEAD_CHANGED",
                source="orchestrator",
                payload={"previous": prev, "provider": pid},
            )
        return pid

    def stopped(self, t):
        from . import strata_lease

        if (row := strata_lease.current(self.e)) and row["task"] == t["task_id"]:
            return False
        return not self.e.db.execute(
            "SELECT 1 FROM units WHERE task=?", (t["task_id"],)
        ).fetchone()

    def quarantine_strata(self):
        # Two successive quarantines can have identical public fields. A
        # monitor may acknowledge only the one observed before its GETs.
        self.save(
            "pool/strata",
            state="OPEN",
            reason="uncertain",
            probe="",
            next=0,
            recovery_id=uuid.uuid4().hex,
        )

    def release_probe(self, pool, task):
        if pool == "kimi":
            self.e.db.execute("UPDATE breaker SET probe='' WHERE probe=?", (task,))
        elif pool and self.read("pool/" + pool).get("probe") == task:
            self.e.db.execute(
                """UPDATE provider_state SET body=json_set(body,'$.probe','')
                   WHERE id=? AND json_extract(body,'$.probe')=?""",
                ("pool/" + pool, task),
            )

    def reconcile_probes(self):
        for pool in {a.pool for a in self.adapters.values()}:
            state = (
                self.e.availability(persist=False)
                if pool == "kimi"
                else self.read("pool/" + pool)
            )
            i = state.get("probe")
            if i and i not in self.e.live:
                # A peer may have committed RUNNING but not registered its first unit.
                try:
                    with self.e.lock(i):
                        if self.stopped({"task_id": i}):
                            self.release_probe(pool, i)
                except ValueError as exc:
                    if str(exc) != "busy":
                        raise

    def data_allowed(self, t, key, *, client=False):
        pid = t["project"]
        grant = self.e.task_project(t)
        if t.get("root", str(grant.root)) != str(grant.root):
            return False
        p = profiles.stored(self.e, pid)[1]
        if t.get("provider") == "strata":
            if key == "strata":
                return (
                    self.strata_allowed(pid, shared=t.get("shared_scope", False))
                    and (
                        t.get("kind") in {"analyze", "research"}
                        or script_drafts.valid(t)
                    )
                    and t.get("role") == "researcher"
                )
            if (
                key != "codex"
                or not grant.strata_codex_fallback
                or key not in grant.providers
            ):
                return False
        elif key == "strata":
            return False
        # Existing trusted Codex client access is distinct from autonomous execution.
        legacy = client and key == "codex" and "providers" not in grant.model_fields_set
        local = (
            key in self.adapters
            and self.adapters[key].billing == "local"
            and not client
        )
        return (
            (legacy or key in grant.providers)
            and (local or not (t.get("local_only") or p.local_only))
            and (p.allowed_providers is None or key in p.allowed_providers)
            and key not in p.forbidden_providers
        )

    def strata_allowed(self, pid, *, shared=False):
        try:
            grant = self.e.read_project(pid, shared=shared)
            p = profiles.stored(self.e, pid)[1]
            return (
                self.e.cfg.strata.enabled
                and grant.strata_readonly
                and "strata" not in p.forbidden_providers
                and (p.allowed_providers is None or "strata" in p.allowed_providers)
                and "strata" in p.role_providers.get("researcher", ["strata"])
            )
        except (ValueError, KeyError, OSError):
            return False

    def choose(self, t, *, observation=None):
        if observation is not None:
            observation.clear()
        if t.get("provider") == "p100":
            return None, "capability"
        from .strata_profiles import QWEN

        if (
            t.get("provider") == "strata"
            and t.get("strata_model", QWEN) != self.e.cfg.strata.model
        ):
            return None, "profile_changed"
        if delivery.ambiguous(t):
            return None, "uncertain"
        if (
            t.get("reason") in {"context", "tool", "incomplete", "invalid_reply"}
            and t.get("provider") == "strata"
        ):
            return None, t["reason"]
        if (
            t.get("provider") == "strata"
            and self.read("pool/strata").get("reason") == "uncertain"
        ):
            return None, "node_draining"
        from . import strata_lease

        if t.get("provider") == "strata" and strata_lease.blocked(self.e):
            return None, "node_draining"
        if not self.stopped(t):
            return None, "worker_stop_unconfirmed"
        e = self.e
        pid = t["project"]
        p = profiles.stored(e, pid)[1]
        profile = t["profile"]
        role = t.get("role", "developer")
        if (
            role not in adapters.ROLES
            or role == "integration_authority"
            or profile["category"] in ("final_review", "integration")
        ):
            return None, "authority_reserved"
        if profile["reason"] in (
            "missing_tool",
            "missing_skill",
            "not_enrolled",
            "archived_project",
            "dependency",
        ):
            return None, profile["reason"]
        access = e.task_project(t)
        from . import routing_scope, supervision

        scope = routing_scope.for_task(e, t, access)
        # Do not silently execute an automatic choice frozen under a different grant.
        chains = self.read("chains")
        use_profile = role not in chains
        if not scope and use_profile and profile["reason"] == "recent_failures":
            if t.get("provider", "auto") == "auto":
                return None, "profile_changed"
            # An explicit preference is independent of historical failures.
            # Do not reuse the obsolete profile order for its fallback either.
            use_profile = False
        if not scope and (t.get("automatic_local") or t.get("advisory")):
            return None, "profile_changed"
        allowed = set(access.providers) - set(t.get("exhausted", []))
        if t.get("provider") == "strata":
            allowed.intersection_update({"codex"})
            if self.strata_allowed(pid, shared=t.get("shared_scope", False)):
                allowed.add("strata")
        else:
            allowed.discard("strata")
        if t.get("order_digest"):
            from . import order_fallback

            if t.get("attempts") or not order_fallback.allowed(
                e, pid, t["order_digest"]
            ):
                return None, "metadata_unavailable"
            allowed.intersection_update({"codex"})
        if t.get("advisory"):
            if (
                not e.cfg.codex_supervision
                or "codex" not in self.adapters
                or self.pool(self.adapters["codex"])["state"] != "CLOSED"
            ):
                return None, "review_unavailable"
            allowed.intersection_update({"codex"})
        if p.allowed_providers is not None:
            allowed.intersection_update(p.allowed_providers)
        allowed.difference_update(p.forbidden_providers)
        if profile["category"] in p.routing:
            allowed.intersection_update(p.routing[profile["category"]].allowed_agents)
        if not p.kimi_enabled or e.options()["pause_kimi"]:
            allowed.discard("kimi")
        if e.options()["force_codex"]:
            allowed.intersection_update(["codex"])
        if t.get("local_only") or p.local_only:
            allowed = {
                k
                for k in allowed
                if k in self.adapters and self.adapters[k].billing == "local"
            }
        chain = chains.get(role, list(self.adapters))
        allowed.intersection_update(chain)
        local = p.role_providers.get(role)
        if local is not None:
            allowed.intersection_update(local)
        preferred = t.get("provider", "auto")
        order = [preferred, *p.preferred_providers, *(local or [])]
        if role == "lead":
            order.append(self.lead(persist=False))
        if use_profile:
            order.append(profile["agent"])
        order.extend(chain)
        needs = {
            adapters.ROLES[role],
            "workspace",
            *p.required_capabilities,
            *t.get("required_capabilities", []),
        }
        if t["kind"] == "task":
            needs.add("script_draft" if script_drafts.valid(t) else "edit")
        owners = allowed.intersection(self.adapters)
        jobs = e.provider_jobs(
            pid,
            category=profile["category"],
            owners=owners,
            adaptive=bool(scope)
            and len(owners) >= 2
            and supervision.automatic(e, t, p),
            scope=scope,
        )
        # RUNNING is deliberately global. Only evidence of the current
        # project and its exact access mode can affect penalties and scores.
        history = [j for j in jobs if scope and scope.matches(j, reviews=True)]
        reason = "review_limit" if t.get("exhausted") else "project_policy"
        candidates = []
        for key in dict.fromkeys(order):
            if (
                key not in allowed
                or key not in self.adapters
                or not self.data_allowed(t, key)
            ):
                continue
            if key == "strata":
                node = getattr(self.adapters[key], "node", None)
                if node and node.admission():
                    reason = node.admission()
                    continue
            a = self.adapters[key]
            if (
                a.quality
                < max(
                    p.min_quality,
                    2 if t["mode"] == "SAFE" or t.get("complexity") == "large" else 1,
                )
                or a.negotiate(needs) != "SUPPORTED"
            ):
                reason = "CAPABILITY_UNSUPPORTED"
                continue
            if t.get("static_read") and key not in ("codex", "kimi"):
                reason = "CAPABILITY_UNSUPPORTED"
                continue
            if key in profile.get("skill_blocks", {}):
                reason = "skill_policy"
                continue
            if (
                not set(profile.get("required_skills", ()))
                <= context.selection(profile, key).keys()
            ):
                reason = "missing_skill"
                continue
            if not context.matches_selection(e, p, profile, key):
                reason = "skill_changed"
                continue
            if not self.usable(a, on_demand=can_wake(t)):
                reason = self.pool(a)["reason"] or "provider_unavailable"
                if key == "strata":
                    reason = supervision.local_state(
                        e, pid, shared=t.get("shared_scope", False)
                    )
                continue
            attempts = t.get("attempts", [])
            if (
                sum(x["provider"] == key and bool(x.get("failed")) for x in attempts)
                >= 2
            ):
                reason = "attempt_limit"
                continue
            if (
                attempts
                and attempts[-1].get("failed")
                and key == attempts[-1]["provider"]
                and self.pool(a)["state"] != "HALF_OPEN"
                and attempts[-1].get("reason") != "interrupted"
                and not (
                    key == "strata"
                    and t.get("read_retry") == "pending"
                    and attempts[-1].get("reason") == "INCOMPLETE"
                )
                and (self.options(key).get("last_success") or 0) <= attempts[-1]["at"]
            ):
                reason = "awaiting_recovery"
                continue
            quota, _ = self.quota(a)
            if (
                quota is not None
                and quota <= p.quota_reserve_percent
                and t["priority"] <= 0
                and (t["mode"] != "SAFE" or t.get("order_digest"))
            ):
                reason = "quota_reserve"
                continue
            busy = sum(j["status"] == "RUNNING" and j["owner"] == key for j in jobs)
            opt = self.options(key)
            if busy >= opt["limit"] or key == "strata" and busy:
                reason = "capacity"
                continue
            recent = [
                j
                for j in history
                if scope.matches(j)
                and j["project"] == pid
                and j["owner"] == key
                and j.get("category") == profile["category"]
            ][:10]
            penalty = sum(
                j["status"] == "REJECTED" or bool(j["tests"] and j["tests"][-1]["exit"])
                for j in recent
            )
            if key == "strata" and t.get("provider") == "strata":
                if script_drafts.valid(t):
                    return key, "strata · local script draft"
                if t.get("strata_route") == "TRIAL":
                    return key, "trial · strata · local read-only"
                return key, "adaptive · strata · local read-only" if t.get(
                    "automatic_local"
                ) else "researcher · explicit Strata"
            candidates.append(
                (order.index(key) + busy + penalty / 2 - opt["priority"], key)
            )
        if not candidates:
            return None, reason
        adjusted = scope and supervision.adjust(
            e, t, p, history, candidates, observation=observation
        )
        if adjusted:
            return adjusted
        score, pick = min(candidates)
        return pick, f"{role} · {pick} · eligible {len(candidates)} · rank {score:g}"

    def begin(self, t, pid, why, model, *, observation=None):
        from . import attempt_environment, briefing

        a = self.adapters[pid]
        i = t["task_id"]
        require(self.e.db.in_transaction, "writer required")
        pool = self.pool(a)
        require(
            self.stopped(t)
            and self._eligible(a, self.options(pid), pool, can_wake(t), probe=False),
            "busy",
        )
        if a.pool == "kimi":
            require(self.e.permit_locked(i), "busy")
        elif pool["state"] == "HALF_OPEN":
            self.save("pool/" + a.pool, state="HALF_OPEN", probe=i)
        if pid == "strata" and t.get("read_retry") == "pending":
            t["read_retry"] = "started"
        prev = t.pop("previous_owner", t["owner"])
        if prev != pid:
            t["sid"] = None
        t.update(
            owner=pid,
            pool=a.pool,
            model=model,
            reason=why,
        )
        t.setdefault("attempts", []).append(
            {
                "provider": pid,
                "at": time.time(),
                "reason": why,
                "environment_schema": attempt_environment.SCHEMA,
                "delivery": "PREPARED",
                "assigned_model": t["model"],
                "assigned_base": t.get("base_revision"),
                # Freeze eligibility before retrieval or a transport failure.
                "rag_assigned": self.e.cfg.agent_rag if briefing.eligible(t) else None,
                "profile_version": (t.get("profile") or {}).get("version"),
            }
        )
        mark = {}
        if pid in ("codex", "kimi"):
            mark = {"assignment": delivery.assignment(t, len(t["attempts"]))}
        if prev not in ("unassigned", pid):
            self.e.emit(
                "FALLBACK_ACTIVATED",
                t,
                payload={
                    "from": prev,
                    "to": pid,
                    "replay": {"attempt": len(t["attempts"]), **mark},
                },
            )
        if (
            mark
            and len(t["attempts"]) == 1
            and observation
            and observation.get("actual") == pid
        ):
            mark["route"] = observation
        assignment = self.e.emit(
            "PROVIDER_ASSIGNED",
            t,
            payload={
                "provider": pid,
                "reason": why,
                "attempt": len(t["attempts"]),
                "replay": delivery.evidence(t, "PREPARED") | mark,
            },
        )
        if pid == "strata" or mark:
            require(assignment, "missing assignment event")
            t["attempts"][-1]["assignment_event"] = assignment

    def finish(self, t, error=None):
        a = self.adapters[t["owner"]]
        b = self.pool(a)
        attempt = t["attempts"][-1]
        attempt.update(end=time.time(), failed=bool(error))
        if not error:
            self.save("provider/" + a.id, last_success=time.time())
            if a.pool == "kimi":
                if self.e.db.in_transaction:
                    self.e.recovered_locked(t["task_id"])
                else:
                    self.e.recovered(t["task_id"])
            elif b["probe"] == t["task_id"]:
                self.save(
                    "pool/" + a.pool,
                    state="CLOSED",
                    reason="",
                    probe="",
                    next=0,
                    failures=0,
                )
                self.e.emit("FALLBACK_RECOVERED", t)
            return
        attempt["reason"] = ERRORS.get(error.reason, error.reason)
        if a.id == "strata" and error.reason == "mode_blocked":
            attempt["failed"] = None
            self.release_probe(a.pool, t["task_id"])
            return
        self.record_failure(a, error, t)

    def record_failure(self, a, error, t=None):
        from .strata_lease import Unconfirmed

        # A separate controller may already have verified this generation.
        # Only the durable SENDING -> VERIFYING transition owns quarantine.
        if a.id == "strata" and isinstance(error, Unconfirmed):
            self.save("provider/strata", last_failure=time.time())
            return
        b = self.pool(a)
        self.save("provider/" + a.id, last_failure=time.time())
        if a.id == "strata" and error.reason == "uncertain":
            self.quarantine_strata()
        elif a.id == "strata" and error.reason in {
            "tool",
            "invalid_reply",
            "context",
            "incomplete",
        }:
            # One invalid response must not block other projects on this node.
            return
        elif a.pool == "kimi":
            if self.e.db.in_transaction:
                self.e.trip_locked(error)
            else:
                self.e.trip(error)
        elif b["state"] != "OPEN":
            cfg = self.e.cfg
            delay = (
                cfg.quota_cooldown
                if error.reason == "quota"
                else min(1800, cfg.retry_base * 2 ** min(10, b["failures"]))
                * random.uniform(0.8, 1.2)
            )
            until = (
                0
                if error.reason in ("auth", "sandbox", "capability")
                else error.until or time.time() + delay
            )
            self.save(
                "pool/" + a.pool,
                state="OPEN",
                reason=error.reason,
                next=until,
                probe="",
                failures=b["failures"] + 1,
            )
        self.e.emit(
            "PROVIDER_UNAVAILABLE",
            t,
            level="warning",
            payload={"pool": a.pool, "error": ERRORS.get(error.reason, error.reason)},
        )
        if error.reason == "quota":
            self.e.emit("QUOTA_EXCEEDED", t)
        # Health probes may access the filesystem. The monitor updates lead
        # after a transactional failure has committed.
        if not self.e.db.in_transaction:
            self.lead()

    def waiting(self, t, why):
        if why == "uncertain" and t.get("attempts"):
            t["attempts"][-1]["delivery"] = "UNKNOWN"
        if t.get("order_digest") and (why != "capacity" or t.get("attempts")):
            if t.get("attempts") and not t["attempts"][-1].get("end"):
                t["attempts"][-1].update(end=time.time(), failed=True, reason=why)
            return self.e.fallback(t, why)
        if t["status"] != WAIT:
            move(t, WAIT, why)
        if t["owner"] != "unassigned":
            t["previous_owner"] = t["owner"]
        t.update(
            owner="unassigned",
            reason=why,
            sid=None,
            approval=None,
            tested=None,
            reviewed=None,
            cursor=0,
        )
        if t.get("attempts") and not t["attempts"][-1].get("end"):
            t["attempts"][-1].update(end=time.time(), failed=True, reason=why)
        self.e.save(t)

    def tick(self):
        e = self.e
        self.lead()
        jobs = e.provider_watch()
        from . import strata_lease

        for pid in self.adapters:
            if (
                self.options(pid)["draining"]
                and not (pid == "strata" and strata_lease.blocked(e))
                and not getattr(self.adapters[pid], "consulting", None)
                and not any(
                    t["owner"] == pid and t["status"] == "RUNNING" for t in jobs
                )
            ):
                self.save("provider/" + pid, enabled=False, draining=False)
                e.emit("PROVIDER_CHANGED", source="orchestrator", agent=pid)
        for t in jobs:
            if t["status"] != WAIT or t["task_id"] in e.live:
                continue
            try:
                with e.lock(t["task_id"]):
                    t = e.task(t["task_id"])
                    if t["status"] == WAIT and t.get("advisory"):
                        e.fallback(t, "advisory_interrupted")
                        continue
                    if (
                        t["status"] == WAIT
                        and not t.get("attempts")
                        and any(
                            e.get(k)["status"] == "PROPOSAL_ACCEPTED"
                            for k in t["depends_on"]
                        )
                        and self.stopped(t)
                    ):
                        e.fallback(t, "dependency")
                        continue
                    if t["status"] == WAIT and self.choose(t)[0]:
                        move(t, "QUEUED", "provider ready")
                        e.save(t)
                        e.start(t["task_id"])
            except (OSError, ValueError):
                continue

    def check_reviewer(self, t, reviewer):
        self.check_review_policy(t, reviewer)
        if reviewer != "human":
            a = self.adapters[reviewer]
            require(
                self.pool(a)["state"] == "CLOSED" and self.quota(a)[0] != 0,
                "independent reviewer required",
            )

    def check_review_policy(self, t, reviewer):
        require(self.stopped(t), "active process")
        if reviewer == "human":
            return
        authors = t.get("authors") or [t["owner"]]
        a = self.adapters.get(reviewer)
        p = profiles.stored(self.e, t["project"])[1]
        require(
            a
            and reviewer not in authors
            and a.supported
            and a.quality >= max(2, p.min_quality)
            and a.billing in ("local", "subscription")
            and "review" in a.capabilities
            and self.options(reviewer)["enabled"]
            and not self.options(reviewer)["paused"],
            "independent reviewer required",
        )
        require(
            self.data_allowed(t, reviewer, client=True)
            and reviewer in self.read("chains").get("code_reviewer", [reviewer])
            and reviewer in p.role_providers.get("code_reviewer", [reviewer])
            and reviewer not in p.forbidden_providers
            and (p.allowed_providers is None or reviewer in p.allowed_providers),
            "reviewer not permitted",
        )
