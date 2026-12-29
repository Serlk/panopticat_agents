"""Verify every referenced object, including offline checkpoints, on backup and restore."""

import json
import secrets
import time

from . import lab_registry as reg
from .policy import require


def require_idle(store):
    from . import strata_lease

    require(
        not strata_lease.blocked(store) and not strata_lease.held(store),
        "reconcile remote inference first",
    )
    # The local receipt can remain live after both participants released.
    require(
        not store.db.execute(
            "SELECT 1 FROM strata_operations WHERE state IS NULL OR state NOT IN ('REFUSED','COMPLETED') LIMIT 1"
        ).fetchone(),
        "reconcile Strata mode first",
    )
    latest = store.db.execute(
        "SELECT body FROM provider_state WHERE id='strata-operation'"
    ).fetchone()
    if latest:
        op = json.loads(latest[0])
        receipt = store.db.execute(
            "SELECT mode,state,reason,updated FROM strata_operations WHERE id=?",
            (op.get("operation_id"),),
        ).fetchone()
        require(
            receipt
            and tuple(receipt)
            == tuple(op.get(k) for k in ("mode", "state", "reason", "updated")),
            "reconcile Strata mode first",
        )
    require(
        not store.db.execute("SELECT 1 FROM units").fetchone()
        and not store.db.execute("SELECT 1 FROM lab_leases").fetchone()
        and not store.db.execute(
            "SELECT 1 FROM lab_workloads WHERE device!='HOST'"
        ).fetchone(),
        "reconcile local jobs first",
    )


def verify(store, target=None):
    require_idle(store)
    from . import lab_lora_data as data

    bases = {}
    objects = set()
    for ns, digest, kind, body in store.db.execute(
        "SELECT scope,digest,kind,body FROM lab_objects"
    ):
        obj = json.loads(body)
        if obj["status"] != "QUARANTINED" and (obj.get("rows", 1) > 0):
            objects.add((ns, digest))
            if kind == "base":
                bases[ns, digest] = data.Architecture.model_validate(
                    obj["architecture"]
                )
    for ns, body in store.db.execute("SELECT scope,body FROM lab_runs"):
        job = json.loads(body)
        require(
            job["status"]
            in {
                "CANCELLED",
                "FAILED",
                "COMPLETED",
                "PAUSED",
                "WAITING_FOR_RESOURCES",
                "QUEUED",
            },
            "reconcile runs first",
        )
        if job["checkpoint"]:
            objects.add((ns, job["checkpoint"]))
    for ns, digest in sorted(objects):
        if (ns, digest) in bases:
            data.copy_base(
                reg.path_for(store.root, ns, digest),
                digest,
                architecture=bases[ns, digest],
                target=reg.path_for(target, ns, digest) if target is not None else None,
            )
            continue
        buf = reg.read(store.root, ns, digest)
        if target is not None:
            require(reg.put(target, ns, buf) == digest, "backup mismatch")
    return len(objects)


def _retain_strata_history(current, restored):
    """A rollback cannot make a consumed request id or generation usable again."""
    for table, key in (("strata_operations", "id"), ("gpu_barrier", "ticket")):
        for row in current.db.execute(f"SELECT * FROM {table}"):
            earlier = restored.db.execute(
                f"SELECT * FROM {table} WHERE {key}=?", (row[0],)
            ).fetchone()
            if earlier is not None:
                require(tuple(earlier) == tuple(row), "conflicting Strata history")
            else:
                marks = ",".join("?" for _ in row)
                restored.db.execute(f"INSERT INTO {table} VALUES ({marks})", tuple(row))
    # Keep only the controller interlock and last settled operation. Do not copy
    # credentials, permissions, model configuration or historical events.
    restored.db.executemany(
        "INSERT OR REPLACE INTO provider_state(id,body) VALUES(?,?)",
        current.db.execute(
            "SELECT id,body FROM provider_state WHERE id IN ('strata-controller','strata-operation')"
        ),
    )


def restrict_restored(current, restored):
    """A backup is never authority to restart work or renew rights."""
    from . import lab_jobs

    require_idle(current)
    require_idle(restored)
    with restored.transaction():
        from . import codex_pressure, index_proposals, lab_capacity, skill_duplicates

        codex_pressure.clear_external(restored)
        skill_duplicates.restrict_restored(current.db, restored.db)
        # Historical mail and process bindings must never revive a handoff.
        restored.db.execute("DELETE FROM coord_members")
        restored.db.execute("DELETE FROM coord_mail")
        restored.db.execute("DELETE FROM coord_drafts")

        restored.db.execute(
            "UPDATE lab_inventory SET status='STALE',body=NULL,script=NULL"
        )
        restored.db.execute("DELETE FROM lab_workloads")
        for row in current.db.execute(
            "SELECT * FROM lab_workloads WHERE device='HOST' AND state='RESERVED'"
        ):
            restored.db.execute(
                "INSERT INTO lab_workloads VALUES(?,?,?,?,?,?,?,?)", tuple(row)
            )
        # The machine's live reservation always wins over a historical snapshot.
        mode, drain = lab_capacity.profile(current)
        restored.db.execute(
            "INSERT OR REPLACE INTO lab_node_policy VALUES('local-cpu',?,?,0)",
            (mode, int(drain)),
        )
        for ns, kind, id, version, body in restored.db.execute(
            "SELECT scope,kind,id,version,body FROM lab_objects WHERE kind IN ('dataset','base','teacher')"
        ).fetchall():
            obj = json.loads(body)
            if obj["status"] != "READY":
                continue
            same = current.db.execute(
                "SELECT body FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=?",
                (ns, kind, id, version),
            ).fetchone()
            if same and json.loads(same[0]) == obj and obj["expires"] > time.time():
                continue
            obj.update(
                status="REVOKED", consent=False, reason="restore_requires_fresh_consent"
            )
            restored.db.execute(
                "UPDATE lab_objects SET body=? WHERE scope=? AND kind=? AND id=? AND version=?",
                (reg.encode(obj).decode(), ns, kind, id, version),
            )
            reg.event(restored, obj["project"], ns, kind, obj)
        # Extension activity and shadow tests do not confer fresh operator consent.
        for ns, id, version, body in restored.db.execute(
            "SELECT scope,id,version,body FROM lab_objects WHERE kind='extension'"
        ).fetchall():
            obj = json.loads(body)
            if obj["status"] in {"ACTIVE", "SHADOW"}:
                obj.update(status="RETIRED")
                restored.db.execute(
                    "UPDATE lab_objects SET body=? WHERE scope=? AND kind='extension' AND id=? AND version=?",
                    (reg.encode(obj).decode(), ns, id, version),
                )
                reg.event(restored, obj["project"], ns, "extension", obj)
        # A restored observation cannot authorize a new trial or inherit approval.
        index_proposals.restrict_restored(restored.db)
        restored.db.execute("""UPDATE lab_objects SET body=json_set(body,'$.historical',json('true'))
            WHERE kind IN ('mcp_trial_cpu','mcp_trial_npu','atlas_trial')""")
        # A restore predating a trial must not make its holdout eligible again.
        # With different meter keys the tags are incomparable. Block only new
        # prospective registrations for the affected scopes in that case.
        if current.db is not restored.db:
            _retain_strata_history(current, restored)
            key_sql = "SELECT salt FROM rag_meter WHERE id=1"
            same_key = (
                current.db.execute(key_sql).fetchone()[0]
                == restored.db.execute(key_sql).fetchone()[0]
            )
            rows = current.db.execute(
                "SELECT scope,tag,trial FROM lab_holdouts WHERE tag!='cat1:legacy-checked'"
                if same_key
                else """SELECT DISTINCT scope,'','incompatible' FROM lab_holdouts WHERE tag NOT GLOB 'cat1:*' AND tag NOT GLOB 'rank1:*' AND tag NOT GLOB 'lora1:*'
                        UNION ALL SELECT scope,tag,trial FROM lab_holdouts WHERE (tag GLOB 'cat1:*' OR tag GLOB 'rank1:*' OR tag GLOB 'lora1:*') AND tag!='cat1:legacy-checked'"""
            )
            restored.db.executemany(
                "INSERT OR IGNORE INTO lab_holdouts VALUES(?,?,?)", rows
            )
            from . import adapter_data, lab_exposure

            lab_exposure.preserve_history(current, restored)
            adapter_data.preserve_history(current, restored)
        # Timing belongs to the original installation, including offline-only pairs.
        restored.db.execute("""
            UPDATE lab_objects SET body=json_set(body,'$.status','HISTORICAL')
            WHERE kind IN ('strata_series','strata_pair','paired_benchmark','paired_plan','classifier_trial','adapter_trial','adapter_report','skill_trial','skill_report','skill_review','skill_release') AND json_extract(body,'$.status')!='HISTORICAL'
        """)
        # Historical approvals are evidence, never authority after a restore.
        for ns, id, version, body in restored.db.execute(
            "SELECT scope,id,version,body FROM lab_objects WHERE kind='model'"
        ).fetchall():
            obj = json.loads(body)
            if obj["status"] in {
                "SHADOW",
                "ACTIVE",
                "APPROVED",
                "RETIRED",
                "VALIDATED",
            }:
                for key in (
                    "signature",
                    "reviewer",
                    "previous",
                    "shadow",
                    "evaluation",
                ):
                    obj.pop(key, None)
                obj.update(
                    status="CANDIDATE",
                    deployment="OFFLINE",
                    safety="UNREVIEWED",
                    assessment_epoch=secrets.token_hex(16),
                )
                restored.db.execute(
                    "UPDATE lab_objects SET body=? WHERE scope=? AND kind='model' AND id=? AND version=?",
                    (reg.encode(obj).decode(), ns, id, version),
                )
                run = lab_jobs.get(restored, id)
                reg.event(restored, run["project"], ns, "model", obj)
        for row in restored.db.execute(
            "SELECT body FROM lab_runs WHERE status IN ('QUEUED','WAITING_FOR_RESOURCES')"
        ).fetchall():
            lab_jobs.save(
                restored, json.loads(row[0]), "PAUSED", "owner_resume_after_restore"
            )
