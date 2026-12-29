"""Private observations only. Never a training dataset or a deployment decision."""

import json
import time

from fastapi import HTTPException, Request

from . import atlas, memory
from . import lab_registry as reg
from .policy import require

KIND = "atlas_evaluation"
KEY = "atlas-search"
# No questions, labels, paths, raw license, hashes of input labels or returned IDs.
FIELDS = [
    "protocol",
    "k",
    "bytes",
    "space",
    "limit",
    "fts",
    "sqlite",
    "snapshot",
    "generation",
    "units",
    "encoded",
    "skipped",
    "files",
    "revision",
    "epoch",
    "cases",
    "positives",
    "controls",
    "capped",
    "guard",
    "calibration",
    "arms",
    "batch_ms",
    "total_ms",
]


PILOT_FIELDS = [
    "protocol",
    "k",
    "limit",
    "fts",
    "snapshot",
    "generation",
    "units",
    "encoded",
    "skipped",
    "files",
    "revision",
    "epoch",
    "cases",
    "positives",
    "controls",
    "capped",
    "limited",
    "empty",
    "multiple_files",
    "changed",
    "false_hits",
    "model_digest",
    "benchmark",
    "search_ms",
    "prediction_ms",
    "prediction_thread_cpu_ms",
    "overhead_ms",
    "coverage",
    "baseline",
    "candidate",
    "delta",
    "total_ms",
]


def binding(e, pid):
    atlas.check_policy(e)
    pin = memory.scope(e, pid, False)[0]
    return reg.scope(e, pid), atlas.fingerprint(pin)


async def prepare(e, pid, bound, result, source, *, registration=None):
    ns, stamp = bound
    require(binding(e, pid) == bound, "changed scope")
    version = e.db.execute(
        "SELECT coalesce(max(version),0)+1 FROM lab_objects WHERE scope=? AND kind=? AND id=?",
        (ns, KIND, KEY),
    ).fetchone()[0]
    meta = {
        "id": KEY,
        "version": version,
        "status": "OBSERVED",
        "created": time.time(),
        "policy": stamp,
    }
    from . import rag_shadow

    pilot = result["protocol"] == rag_shadow.PROTOCOL
    require(not pilot or (registration and "trial" in result), "unregistered rerank")
    report = {k: result[k] for k in (PILOT_FIELDS if pilot else FIELDS)}
    if "trial" in result:
        meta["registration"] = registration
        report["trial"] = result["trial"]
    if "budget" in result:
        report["budget"] = result["budget"]
    report.update(origin=source.origin, judgment=source.judgment)
    blob = reg.encode({"kind": KIND, "scope": ns, "meta": meta, "report": report})
    digest = await memory.bounded_read(reg.put, e.root, ns, blob)
    return meta | {"digest": digest}


def register(e, pid, bound, obj):
    require(binding(e, pid) == bound, "changed scope")
    reg.register(e, pid, bound[0], KIND, obj)
    return {"version": obj["version"], "created": obj["created"]}


async def read(e, pid, version, authorize):
    ns, stamp = binding(e, pid)
    versions = [
        row[0]
        for row in e.db.execute(
            """SELECT version FROM lab_objects WHERE scope=? AND kind=? AND id=?
        AND json_extract(body,'$.policy')=? AND json_extract(body,'$.status')='OBSERVED'
        ORDER BY version DESC LIMIT 20""",
            (ns, KIND, KEY, stamp),
        )
    ]
    if not versions and version == 0:
        return {"versions": [], "report": None}
    version = version or versions[0]
    obj = reg.fetch(e, ns, KIND, KEY, version)
    require(
        obj["policy"] == stamp
        and obj["status"] == "OBSERVED"
        and obj["version"] == version
        and obj["id"] == KEY,
        "unavailable",
    )
    digest = obj.pop("digest")
    data = json.loads(await memory.bounded_read(reg.read, e.root, ns, digest))
    authorize()
    require(
        binding(e, pid) == (ns, stamp)
        and data["scope"] == ns
        and data["kind"] == KIND
        and data["meta"] == obj
        and reg.fetch(e, ns, KIND, KEY, version) == obj | {"digest": digest},
        "report binding",
    )
    if "registration" in obj or "trial" in data["report"]:
        from . import rag_trial

        rag_trial.verify_archive(e, ns, obj, digest, data["report"])
    return {
        "versions": versions,
        "report": data["report"]
        | {"archive": {"version": version, "created": obj["created"]}},
    }


def mount(app, e, auth, config):
    @app.get("/api/index/{pid}/reports")
    async def report(pid: str, r: Request, version: int = 0):
        def authorize():
            if auth.check(r)["role"] != "control":
                raise HTTPException(403)
            config()

        authorize()
        try:
            require(0 <= version < 2**63, "invalid version")
            return await read(e, pid, version, authorize)
        except (*atlas.ERRORS, RecursionError):
            raise HTTPException(409, "Unavailable evaluation report") from None
