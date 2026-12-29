"""Authenticated operator projections. No general file import or model code via HTTP."""

import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Literal

import psutil
from cryptography.exceptions import InvalidSignature
from fastapi import HTTPException, Request

from . import (
    adapter_data,
    adapter_trial,
    classifier_trial,
    lab_capacity,
    lab_expenses,
    lab_inventory,
    lab_lifecycle,
    lab_metrics,
    lab_pilots,
    lab_plugins,
    lab_recipe_pair,
    lab_release,
    lab_risk,
    lab_workloads,
    local_order,
    pilot_inputs,
    route_shadow,
    shadow_policy,
    skill_evidence,
    strata_costs,
    strata_lease,
    strata_series,
)
from . import lab_jobs as jobs
from . import lab_registry as reg
from .policy import Strict, require
from .store import WriterBusy


class Promotion(Strict):
    action: Literal["activate", "rollback", "disable"]
    id: reg.ID
    digest: reg.Digest
    confirmed: bool


def sensor(path, upper):
    try:
        n = int(path.read_text().strip())
        return n if 0 <= n <= upper else None
    except (ValueError, OSError):
        return None


def local_sensors(root=Path("/sys/class")):
    # Bounded Linux kernel telemetry. No process arguments, PCI paths or labels.
    cards = []
    for number in range(16):
        device = root / "drm" / f"card{number}" / "device"
        if not device.is_dir():
            continue

        def mib(name, device=device):
            size = sensor(device / name, 2**44)
            return size // 1048576 if size is not None else None

        cards.append(
            {
                "index": number,
                "busy_percent": sensor(device / "gpu_busy_percent", 100),
                "vram_used_mb": mib("mem_info_vram_used"),
                "vram_total_mb": mib("mem_info_vram_total"),
            }
        )
    temperatures = []
    for index in range(16):
        zone = root / "thermal" / f"thermal_zone{index}"
        try:
            if zone.joinpath("type").read_text().strip() not in (
                "x86_pkg_temp",
                "cpu-thermal",
                "cpu_thermal",
            ):
                continue
        except (OSError, ValueError):
            continue
        value = sensor(zone / "temp", 200000)
        if value is not None:
            temperatures.append(value / 1000)
    return cards, max(temperatures, default=None)


def local_reservations(e, pid=None):
    lease, workloads = lab_workloads.projection(e, pid)
    mode, drain = lab_capacity.profile(e)
    blocked = lab_capacity.blocked(e)
    return {
        "mode": mode,
        "draining": drain,
        "reservation": blocked,
        "npu_reservation": lab_workloads.reason(e, "NPU"),
        "training": jobs.can_train()
        and not blocked
        and not e.db.execute("SELECT 1 FROM lab_leases").fetchone(),
        "lease": lease,
        "workloads": workloads,
    }


def nodes(e, pid=None):
    reservations = local_reservations(e, pid)
    cards, temp = local_sensors()
    memory = psutil.virtual_memory()
    local = {
        "id": jobs.CPU,
        **reservations,
        "health": "ONLINE",
        "cpu_percent": psutil.cpu_percent(),
        "logical_cpus": psutil.cpu_count(),
        "ram_free_mb": memory.available // 1048576,
        "ram_total_mb": memory.total // 1048576,
        "disk_free_mb": shutil.disk_usage(e.root).free // 1048576,
        "vram_used_mb": cards[0]["vram_used_mb"] if len(cards) == 1 else None,
        "temperature_c": temp,
        "gpus": cards,
        "process_count": len(psutil.pids()),
        "npu": local_order.present(),
        "observed_at": time.time(),
    }
    a = e.providers.adapters.get("strata")
    remote = strata_lease.projection(e, pid)
    controller = getattr(a, "node", None)
    if not controller and not remote and not e.cfg.strata.enabled:
        return [local]
    node = controller.projection() if controller else {"last": None, "status": {}}
    options = e.providers.options("strata")
    fresh = bool(
        node["last"] and not a.node.error and 0 <= time.time() - node["last"] < 36
    )
    s = node["status"] if fresh and node.get("status") else {}
    reason = controller.admission() if fresh else "UNKNOWN"
    if remote:
        reason = remote[0]["state"] if remote[0]["state"] != "ACTIVE" else "busy"
    elif not options["enabled"] or not e.cfg.strata.enabled:
        reason = "DISABLED"
    elif options["draining"] or options["paused"]:
        reason = "draining"
    elif not reason:
        reason = "" if e.providers.strata_snapshot_ready() else "PROVIDER_UNAVAILABLE"
    return [
        local,
        {
            "id": "strata",
            "mode": s.get("mode", "UNKNOWN").upper(),
            "health": "ONLINE" if fresh else "STALE",
            "observed_at": node["last"] or None,
            "cpu_percent": None,
            "gpu_percent": s.get("busy_pct"),
            "ram_free_mb": s.get("ram_available_mib"),
            "vram_used_mb": s.get("vram_mib"),
            "temperature_c": s.get("hotspot_c"),
            "npu": None,
            "training": False,
            "lease": None,
            "loaded": s.get("loaded"),
            "inference_active": s.get("active"),
            "inference_queued": s.get("queued"),
            "game": s.get("game"),
            "draining": bool(
                options["draining"] or (controller and controller.blocked)
            ),
            "admission": reason,
            "workloads": remote,
            "project_read": e.providers.strata_allowed(pid) if pid else None,
            "model": s.get("model"),
            "recovery": "GENERATION_REQUIRED"
            if e.cfg.strata.fence_node_id
            else "OPERATOR",
            "access": "LOOPBACK_TUNNEL",
            "capabilities": sorted(a.capabilities) if a else [],
        },
    ]


def view(e, pid):
    from .strata_profiles import QWEN

    ns = reg.scope(e, pid)
    datasets = [reg.permissions(row) for row in reg.entries(e, ns, "dataset")]
    from . import lab_distill, lab_lora, lab_measurements, lab_paired

    for d in datasets:
        if d.get("format") == adapter_data.FORMAT:
            d["lora_ready"] = False
            try:
                adapter_trial.rights(e, ns, d)
            except adapter_trial.ERRORS:
                d.update(evaluate=False, reason="invalid_training_grants")
        elif d["method"] in lab_lora.METHODS:
            block = lab_lora.readiness(e, ns, d)
            d["lora_ready"] = not block
            if block == "invalid_training_grants" and d["status"] == "READY":
                d.update(train=False, evaluate=False, reason=block)
    models = reg.entries(e, ns, "model")
    active = lab_release.active_slots(e, ns)
    # Reserve room for deployed models before truncating the registry page.
    # Sanitize copies only: the active records are needed for binding checks.
    live_ids = {m["id"] for m in active.values()}
    models = (
        [dict(m) for m in active.values()]
        + [m for m in models if m["id"] not in live_ids]
    )[:100]
    for model in models:
        model["eligibility"] = "CHECK_ON_USE"
        model.pop("signature", None)
        model.pop("reviewer", None)
        if model.get("format") == lab_lora.FORMAT:
            model.update(eligibility="BLOCKED", block_reason="offline_adapter")
        if "evaluation" in model:
            info = model["evaluation"]
            if not info.get("comparison"):
                model.update(
                    eligibility="BLOCKED", block_reason="reassessment_required"
                )
            elif model["status"] in {
                "VALIDATED",
                "SHADOW",
                "APPROVED",
            } and not lab_pilots.same_active(model, active.get(lab_pilots.slot(model))):
                model.update(eligibility="BLOCKED", block_reason="active_changed")
            if not reg.permissions(
                reg.fetch(e, ns, "dataset", info["dataset"], info["version"])
            )["evaluate"]:
                model["eligibility"] = "BLOCKED"
        if model.get("dataset"):
            d = reg.permissions(
                reg.fetch(e, ns, "dataset", model["dataset"], model["dataset_version"])
            )
            target = d.get("benchmark", {}).get("target")
            if model["status"] in {"VALIDATED", "SHADOW", "APPROVED"} and (
                (
                    classifier_trial.applies(d)
                    and not model.get("evaluation", {}).get("trial_digest")
                )
                or (
                    target == "fusion_relevance"
                    and not model.get("evaluation", {}).get("rank_claims")
                )
            ):
                model.update(
                    eligibility="BLOCKED", block_reason="reassessment_required"
                )
            if target in reg.DIAGNOSTICS:
                model["diagnostic"] = target
            if lab_release.extraction(d):
                model.update(eligibility="BLOCKED", block_reason="offline_extract")
            if not d["train"] or not d["evaluate"] or "serve" not in d["purposes"]:
                model["eligibility"] = "BLOCKED"
    runs = [
        json.loads(r[0])
        for r in e.db.execute(
            "SELECT body FROM lab_runs WHERE scope=? ORDER BY created DESC LIMIT 50",
            (ns,),
        )
    ]
    experiments = [
        {
            "id": r["id"],
            "baseline": r["base_model"],
            "candidate": r["method"],
            "status": r["status"],
            "metrics": r["metrics"],
        }
        for r in runs
    ]
    workflows = lab_lifecycle.Workflows()
    skills = skill_evidence.Ledger(e, pid)
    metrics = lab_metrics.cohorts(e, pid, workflows=workflows, skills=skills)
    machines = nodes(e, pid)
    comparisons = lab_pilots.public(e, ns, active)
    trials = classifier_trial.public(e, ns)
    adapters = adapter_trial.public(e, pid, ns)
    expenses = lab_expenses.project(e, pid, ns, runs, comparisons, trials, adapters)
    lab_measurements.attach(e, pid, ns, active, comparisons)
    extensions = lab_recipe_pair.listing(e, ns)
    return {
        "plugins": lab_plugins.catalog()
        | lab_plugins.cards(e, pid, ns, metrics, machines[0]),
        "risks": lab_risk.project_risks(e, pid),
        "extension_generation": lab_recipe_pair.generation(e, ns)
        if any(
            row.get("kind") in ("tool", "skill") and row.get("status") == "SHADOW"
            for row in extensions
        )
        else None,
        "extensions": extensions,
        "shadow": shadow_policy.report(e, pid, metrics),
        "route_shadow": route_shadow.report(e, pid, ns),
        "version": 1,
        "project": pid,
        "nodes": machines,
        "reservation_feed": 1,
        "strata_pair": int(e.cfg.strata.model == QWEN),
        "strata_series": strata_series.listing(e, ns),
        "strata_costs": strata_costs.project(e, ns),
        "inventory": lab_inventory.listing(e),
        "teachers": [
            lab_distill.summary(e, ns, teacher)
            for teacher in reg.entries(e, ns, "teacher")
        ],
        "datasets": datasets,
        "pilot_inputs": pilot_inputs.view(
            e, pid, ns, datasets, models, active=active, adapters=adapters
        ),
        "models": models,
        "jobs": runs,
        "start_receipts": jobs.unread(e, pid, ns),
        "experiments": experiments,
        "comparisons": comparisons,
        "classifier_trials": trials,
        "adapter_trials": adapters,
        "training_costs": expenses,
        "paired": lab_paired.public(e, pid, ns),
        "efficiency": metrics,
        "skill_evidence": skills.result(),
        "workflows": workflows.result(),
        "rag_costs": workflows.rag_report(),
    }


def mount(app, e, auth, config):
    from . import lab_periods, strata_pair

    strata_pair.mount(app, e, auth, config)
    lab_periods.mount(app, e, auth, config)

    @app.get("/api/lab/{pid}")
    async def report(pid: str, r: Request):
        if auth.check(r)["role"] != "control":
            raise HTTPException(403)
        try:
            config()
            e.assert_current()
            ns, settings = reg.scope(e, pid), e.cfg.model_dump()
            # Owner CLIs use other connections. Reject a mixed report on a
            # concurrent change to its grants or model registry, without
            # invalidating the page for unrelated agent activity in the WAL.
            seq = e.db.execute(
                "SELECT coalesce(max(seq),0) FROM lab_history WHERE scope=?", (ns,)
            ).fetchone()[0]
            data = view(e, pid)
            config()
            e.assert_current()
            require(
                ns == reg.scope(e, pid)
                and settings == e.cfg.model_dump()
                and not e.db.execute(
                    """SELECT 1 FROM lab_history WHERE scope=? AND seq>?
                    AND kind IN ('dataset','base','teacher','model') LIMIT 1""",
                    (ns, seq),
                ).fetchone(),
                "report binding changed",
            )
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            return data
        except (ValueError, OSError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Unavailable project") from None

    @app.get("/api/lab/{pid}/nodes")
    async def reservations(pid: str, r: Request):
        """Read only current reservations, including unpersisted retirement.

        Keep the inventory, sensors and provider admission probes on the
        slower report path. Even a breaker lookup can try to write to WAL.
        """
        if auth.check(r)["role"] != "control":
            raise HTTPException(403)
        try:
            config()
            reg.scope(e, pid)
            return {
                "version": 1,
                "project": pid,
                "local": local_reservations(e, pid),
                "remote": strata_lease.projection(e, pid),
                "observed_at": time.time(),
            }
        except (ValueError, OSError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Unavailable project") from None

    @app.get("/api/lab/{pid}/output/{event_id}")
    async def history_output(pid: str, event_id: int, r: Request, offset: int = 0):
        """One bounded page for a specific operator-selected publication."""
        from . import lab_replay

        if auth.check(r)["role"] != "control":
            raise HTTPException(403)
        try:
            config()
            bindings = e.cfg.model_dump()
            ns = reg.scope(e, pid)
            refs = r.headers.getlist("x-output-reference")
            require(len(refs) == 1, "one output reference required")
            ref = refs[0]
            if ref.startswith("adr1."):
                from . import decision_compare

                page = await decision_compare.renamed_check(
                    e, pid, event_id, ref, offset
                )
            else:
                page = lab_replay.read_output(e, pid, event_id, ref, offset)
            config()
            require(
                bindings == e.cfg.model_dump() and ns == reg.scope(e, pid),
                "binding changed",
            )
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            return page
        except (
            ValueError,
            OSError,
            RuntimeError,
            sqlite3.Error,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ):
            raise HTTPException(409, "Output unavailable") from None

    @app.get("/api/lab/{pid}/evaluation")
    async def historical_result(pid: str, r: Request):
        from . import lab_result

        def authorize():
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            config()

        authorize()
        try:
            settings = e.cfg.model_dump()
            data = await lab_result.read(
                e, pid, r.headers.get("x-evaluation-reference")
            )
            authorize()
            require(e.cfg.model_dump() == settings, "configuration changed")
            return data
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - never disclose artifact contents or grants
            raise HTTPException(409, "Evaluation unavailable") from None

    @app.get("/api/lab/{pid}/decision-comparison")
    async def compare_decisions(pid: str, r: Request):
        from . import decision_compare

        def authorize():
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            config()

        authorize()
        try:
            settings = e.cfg.model_dump()
            target = r.headers.getlist("x-decision-reference")
            baseline = r.headers.getlist("x-decision-baseline")
            require(len(target) == 1 and len(baseline) <= 1, "invalid references")
            data = await decision_compare.read(
                e, pid, target[0], baseline[0] if baseline else None
            )
            authorize()
            require(e.cfg.model_dump() == settings, "configuration changed")
            return data
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - never disclose source data or access decisions
            raise HTTPException(409, "Decision comparison unavailable") from None

    @app.get("/api/lab/{pid}/experience")
    async def experience_view(
        pid: str, r: Request, before: float | None = None, cursor: str | None = None
    ):
        if auth.check(r)["role"] != "control":
            raise HTTPException(403)
        from . import experience, lab_replay

        try:
            config()
            bindings = e.cfg.model_dump()
            ns = reg.scope(e, pid)
            replay = lab_replay.resume(cursor, before)
            result = await experience.async_snapshot(
                e, pid, before=replay.get("before", before), replay=replay
            )
            config()
            require(
                bindings == e.cfg.model_dump() and ns == reg.scope(e, pid),
                "binding changed",
            )
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            return result
        except experience.HistoryBusy:
            raise HTTPException(
                429, "History busy", headers={"Retry-After": "1"}
            ) from None
        except (ValueError, OSError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Unavailable project") from None

    @app.post("/api/lab/{pid}/training-check")
    async def training_check(pid: str, r: Request):
        auth.check(r, True)
        try:
            config()
            e.assert_current()
            ns, settings = reg.scope(e, pid), e.cfg.model_dump()
            plan = jobs.TrainingInputs.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            result = jobs.prepare(e, pid, ns, plan)
            auth.check(r, True)
            config()
            e.assert_current()
            require(
                ns == reg.scope(e, pid) and settings == e.cfg.model_dump(),
                "project changed",
            )
            return result
        except (ValueError, KeyError, OSError, TypeError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Training check unavailable") from None

    @app.post("/api/lab/{pid}/training-receipts")
    async def acknowledge_start(pid: str, r: Request):
        def authorize():
            auth.check(r, True)
            config()

        authorize()
        try:
            receipt = jobs.Acknowledge.model_validate(
                json.loads(await r.body(), object_pairs_hook=reg.unique)
            )
            await jobs.acknowledge(e, pid, receipt, authorize)
            return {"ok": True}
        except WriterBusy:
            raise HTTPException(503, "database busy") from None
        except (ValueError, OSError, TypeError, RuntimeError, sqlite3.Error):
            raise HTTPException(409, "Receipt unavailable") from None

    @app.post("/api/lab/{pid}")
    async def change(pid: str, r: Request):
        auth.check(r, True)
        try:
            config()
            body = json.loads(await r.body(), object_pairs_hook=reg.unique)
            if not isinstance(body, dict):
                raise TypeError("invalid input")
            if body.get("action") == "compare_extensions":
                auth.check(r, True)
                config()
                try:
                    return lab_recipe_pair.compare(
                        e, pid, lab_recipe_pair.Pair.model_validate(body)
                    )
                except (*lab_plugins.DENIALS, RecursionError):
                    raise HTTPException(409, "Comparison unavailable") from None

            def authorize():
                auth.check(r, True)
                config()

            if body.get("action") in ("history_preview", "history_restore"):
                from . import lab_restore

                model = (
                    lab_restore.Preview
                    if body["action"] == "history_preview"
                    else lab_restore.Restore
                )
                return await lab_restore.run(
                    e, pid, model.model_validate(body), authorize
                )
            if body.get("action") in ("activate", "disable", "rollback"):
                op = Promotion.model_validate(body)
                require(op.confirmed, "operator confirmation required")
                return {
                    "status": lab_release.transition(
                        e, pid, op.id, op.action, op.digest, confirmed=op.confirmed
                    )
                }
            if body.get("action") == "start":
                try:
                    i = await jobs.request_launch(
                        e, pid, jobs.Start.model_validate(body), authorize
                    )
                except jobs.StaleStart:
                    raise HTTPException(
                        409,
                        "Check previous run again",
                        headers={"X-Training-Admission": "stale"},
                    ) from None
                except (jobs.LaunchRefused, jobs.LaunchBusy) as exc:
                    busy = isinstance(exc, WriterBusy)
                    raise HTTPException(
                        503 if busy else 409,
                        "database busy" if busy else "Action refused",
                        headers={"X-Training-Admission": "refused"},
                    ) from None
                return {"id": i}
            if body.get("action") == "revoke":
                req = jobs.Revoke.model_validate(body)
                await reg.request_revoke(e, pid, req, authorize)
            else:
                await jobs.request_control(
                    e, pid, jobs.Control.model_validate(body), authorize
                )
            return {"ok": True}
        except WriterBusy:
            raise HTTPException(503, "database busy") from None
        except (
            InvalidSignature,
            ValueError,
            OSError,
            TypeError,
            RuntimeError,
            sqlite3.Error,
        ):
            raise HTTPException(409, "Action refused") from None
