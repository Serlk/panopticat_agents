"""Private, content-addressed Lab inputs. No implicit training rights from engine events."""

import csv
import hashlib
import io
import json
import math
import os
import re
import stat
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import Field

from . import registry
from .admin import identity
from .policy import ROOT, SENSITIVE_PATTERN, Strict, require
from .profiles import Category
from .store import bounded_writer

# Index immutable start parameters, including runs written before receipt
# support. Extract scalar fields so JSON object order never affects matching.
TRAINING_INPUTS = """CASE WHEN json_valid(body) THEN json_extract(body,
 '$.dataset','$.version','$.digest','$.method','$.epochs','$.seed',
 '$.adapter.base.id','$.adapter.base.version','$.adapter.base.digest',
 '$.adapter.rank','$.adapter.last_layers','$.adapter.learning_rate',
 '$.adapter.accumulation','$.adapter.checkpointing','$.adapter.beta',
 '$.adapter.distillation.teacher.id','$.adapter.distillation.teacher.version',
 '$.adapter.distillation.teacher.digest','$.adapter.distillation.targets',
 '$.adapter.distillation.temperature') END"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS lab_objects(
 scope TEXT,kind TEXT,id TEXT,version INTEGER,digest TEXT,body TEXT NOT NULL,
 PRIMARY KEY(scope,kind,id,version)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lab_holdouts(
 scope TEXT,tag TEXT,trial TEXT NOT NULL,PRIMARY KEY(scope,tag)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lab_holdout_trial ON lab_holdouts(scope,trial,tag)
 WHERE trial!='category-exploration';
CREATE INDEX IF NOT EXISTS lab_dataset_content ON lab_objects(scope,digest)
 WHERE kind='dataset';

-- A new installation (or a restored branch) starts unseeded. Until the first
-- confirmation all objects for the corresponding project and method are pending.
CREATE TABLE IF NOT EXISTS lab_exposure_scopes(
 scope TEXT,method TEXT,step INTEGER NOT NULL DEFAULT 0,
 last_id TEXT DEFAULT '',last_version INTEGER DEFAULT 0,
 PRIMARY KEY(scope,method)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lab_exposure_pending(
 scope TEXT,method TEXT,kind TEXT,id TEXT,version INTEGER,
 PRIMARY KEY(scope,method,kind,id,version)) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS lab_exposure_insert AFTER INSERT ON lab_objects
 WHEN NEW.kind IN ('comparison','paired_benchmark','paired_plan','dataset')
 BEGIN
 INSERT OR IGNORE INTO lab_exposure_pending
 SELECT scope,method,NEW.kind,NEW.id,NEW.version FROM lab_exposure_scopes WHERE scope=NEW.scope;
 END;
CREATE TRIGGER IF NOT EXISTS lab_exposure_update AFTER UPDATE OF body,digest ON lab_objects
 WHEN NEW.kind IN ('comparison','paired_benchmark','paired_plan','dataset')
 BEGIN
 INSERT OR IGNORE INTO lab_exposure_pending
 SELECT scope,method,NEW.kind,NEW.id,NEW.version FROM lab_exposure_scopes WHERE scope=NEW.scope;
 END;
CREATE TRIGGER IF NOT EXISTS lab_exposure_invalidate AFTER DELETE ON lab_holdouts
 WHEN OLD.tag GLOB 'cat1:*' OR OLD.tag GLOB 'rank1:*'
 BEGIN
 DELETE FROM lab_exposure_scopes WHERE scope=OLD.scope;
 END;
CREATE TABLE IF NOT EXISTS lab_runs(
 id TEXT PRIMARY KEY,scope TEXT NOT NULL,project TEXT NOT NULL,request TEXT NOT NULL,
 status TEXT NOT NULL,created REAL NOT NULL,body TEXT NOT NULL,UNIQUE(scope,request));
CREATE INDEX IF NOT EXISTS lab_state ON lab_runs(status,created);
CREATE INDEX IF NOT EXISTS lab_project ON lab_runs(scope,created DESC);
CREATE TABLE IF NOT EXISTS lab_unread_starts(
 scope TEXT NOT NULL,run TEXT NOT NULL,PRIMARY KEY(scope,run)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lab_inventory(
 node TEXT PRIMARY KEY,endpoint TEXT NOT NULL,mode TEXT NOT NULL,ticket TEXT NOT NULL,
 observed REAL NOT NULL,script TEXT,status TEXT NOT NULL,body TEXT) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lab_node_policy(
 node TEXT PRIMARY KEY,profile TEXT NOT NULL,draining INTEGER NOT NULL,updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS lab_leases(
 node TEXT PRIMARY KEY,run TEXT UNIQUE,acquired REAL,heartbeat REAL);
CREATE TABLE IF NOT EXISTS lab_workloads(
 lane TEXT PRIMARY KEY, token TEXT NOT NULL UNIQUE, device TEXT NOT NULL, kind TEXT NOT NULL,
 owner TEXT NOT NULL UNIQUE, acquired REAL NOT NULL, heartbeat REAL, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS lab_history(
 seq INTEGER PRIMARY KEY,scope TEXT NOT NULL,kind TEXT NOT NULL,id TEXT,version INTEGER,
 status TEXT,digest TEXT,at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS lab_versions ON lab_history(scope,seq);
CREATE INDEX IF NOT EXISTS lab_reference_pages ON lab_history(seq)
 WHERE kind='rag_reference' AND status='ATTACHED';
CREATE INDEX IF NOT EXISTS lab_event_versions ON lab_history(scope,kind,id,seq);
CREATE INDEX IF NOT EXISTS lab_strata_series ON lab_history(scope,seq)
 WHERE kind='strata_series' AND status='READY' AND version=1;
CREATE INDEX IF NOT EXISTS lab_strata_pair_starts ON lab_history(scope,seq)
 WHERE kind='strata_pair' AND status='STARTED' AND version=1;
CREATE INDEX IF NOT EXISTS lab_trial_pages ON lab_history(kind,seq)
 WHERE kind IN ('mcp_trial_cpu','mcp_trial_npu') AND version=1;
"""
SCHEMA += f"CREATE INDEX IF NOT EXISTS lab_start_inputs_v1 ON lab_runs(scope,{TRAINING_INPUTS});"
ID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,62}$")]
Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
Version = Annotated[int, Field(ge=1, le=1_000_000)]
BOUND = 4 * 1024**2
Method = Literal["linear", "rerank"]
Diagnostic = Literal[
    "diag_auth",
    "diag_quota",
    "diag_rate_limit",
    "diag_network",
    "diag_timeout",
    "diag_kill",
    "diag_traceback",
    "diag_structured",
    "diag_known_issue",
    "diag_memory",
    "diag_storage",
]
DIAGNOSTICS = get_args(Diagnostic)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(v):
    return json.dumps(
        v, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def service_digest(extra=()):
    """Hash every byte on each call, resolving the common parent only once."""
    directory = ROOT / "worker"
    require(directory.resolve(strict=True) == directory, "unsafe service root")
    parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        before = os.fstat(parent)
        modules = {}
        with os.scandir(parent) as entries:
            for entry in entries:
                if entry.name.endswith(".py"):
                    require(len(modules) < 512, "source count")
                    modules["worker/" + entry.name] = entry.name
        require(modules, "source count")
        files = {}
        remaining = 8 * 1024**2
        for path in sorted(set(extra).union(modules)):
            source = ROOT / path
            limit = min(remaining, BOUND)
            if path in modules:
                fd = os.open(
                    modules[path],
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=parent,
                )
                raw = _regular_bytes(
                    fd, limit, allow_empty=path == "worker/__init__.py"
                )
            else:
                raw = regular(source, limit)
            remaining -= len(raw)
            files[path] = sha(raw)
        after = directory.lstat()
        require(
            os.path.samestat(before, after)
            and before.st_ctime_ns == after.st_ctime_ns
            and directory.resolve(strict=True) == directory,
            "service source changed",
        )
    finally:
        os.close(parent)
    return sha(encode(files))


def scope(e, pid):
    root = registry.verify(e, pid)
    require(not e.archived(pid) and (root / ".git").is_dir(), "inactive project")
    return sha(encode([pid, identity(root)]))


def regular(path, limit=BOUND):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path, "unsafe source")
    fd = os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY)
    return _regular_bytes(fd, limit)


def _regular_bytes(fd, limit, *, allow_empty=False):
    with os.fdopen(fd, "rb") as f:
        s = os.fstat(f.fileno())
        require(
            stat.S_ISREG(s.st_mode)
            and s.st_nlink == 1
            and s.st_uid == os.getuid()
            and not s.st_mode & 0o022
            and (s.st_size > 0 or allow_empty)
            and s.st_size <= limit,
            "unsafe file",
        )
        data = f.read(s.st_size + 1)
        require(
            len(data) == s.st_size and os.fstat(fd).st_ctime_ns == s.st_ctime_ns,
            "source changed",
        )
        return data


def path_for(root, ns, digest, *, create=True):
    require(
        all(re.fullmatch("[a-f0-9]{64}", k) for k in (ns, digest)), "invalid address"
    )
    for d in (root / "lab-blobs", root / "lab-blobs" / ns):
        if create and not d.exists():
            d.mkdir(mode=0o700, exist_ok=True)
        s = d.lstat()
        require(
            d.resolve() == d
            and stat.S_ISDIR(s.st_mode)
            and s.st_uid == os.getuid()
            and not s.st_mode & 0o077,
            "unsafe storage",
        )
    return d / digest


def read(root, ns, digest):
    data = regular(path_for(root, ns, digest, create=False))
    require(sha(data) == digest, "artifact mismatch")
    return data


def put(root, ns, data):
    require(0 < len(data) <= BOUND, "artifact size")
    digest = sha(data)
    dst = path_for(root, ns, digest)
    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            try:
                os.link(tmp.name, dst)
            except FileExistsError:
                pass
        finally:
            os.unlink(tmp.name)
        fd = os.open(dst.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    read(root, ns, digest)
    return digest


class Benchmark(Strict):
    # Independently prepared feature contract. This is data, never a path or code.
    target: Category | Literal["fusion_relevance", "context_extract"] | Diagnostic
    features_sha256: Digest
    revision: str = Field(pattern=r"^(?:[a-f0-9]{40}|[a-f0-9]{64})$")
    configuration_sha256: Digest


class Manifest(Strict):
    benchmark: Benchmark | None = None
    schema_version: Literal[1]
    id: ID
    version: Version
    project: ID
    method: Method
    format: Literal["jsonl", "csv", "parquet"]
    origin: Literal["independent_owner", "independent_open", "measurements", "unknown"]
    author: ID
    ownership: ID
    license: ID
    consent: bool
    independent: bool
    purposes: list[Literal["train", "evaluate", "export", "serve"]] = Field(
        max_length=4
    )
    restrictions: Literal["local_only", "unknown"]
    confidentiality: Literal["project", "private"]
    source_sha256: Digest
    lineage: list[Digest] = Field(min_length=1, max_length=32)
    retention: Literal["owner_managed"] = "owner_managed"
    expires: int = Field(gt=0, lt=10**11)


class Numeric(Strict):
    # Only independently prepared, pre-split numeric features. No free text.
    split: Literal["train", "validation", "test"]
    group: ID
    x: list[float] = Field(min_length=1, max_length=128)
    y: Literal[0, 1]


def unique(items):
    result = {}
    for k, v in items:
        require(k not in result, "duplicate field")
        result[k] = v
    return result


def rows(raw, fmt, method, *, reject_repeated=False):
    require(fmt in ("jsonl", "csv"), "unknown numeric text format")
    require(
        not SENSITIVE_PATTERN.search(raw)
        and not re.search(rb"@|(?:\+?\d[ -]){8,}|\b\d{10,15}\b", raw),
        "sensitive input",
    )
    text = raw.decode("utf-8-sig")
    if fmt == "csv":
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        require(reader.fieldnames == ["split", "group", "x", "y"], "invalid header")

        def parse(d):
            require(
                set(d) == {"split", "group", "x", "y"} and d["y"] in ("0", "1"),
                "invalid CSV",
            )
            return d | {"x": json.loads(d["x"]), "y": int(d["y"])}

        items = map(parse, reader)
    else:
        items = (
            json.loads(line, object_pairs_hook=unique)
            for line in text.splitlines()
            if line.strip()
        )
    output = []
    groups = {}
    seen = {}
    dims = None
    for number, item in enumerate(items):
        require(
            number < 10000 and type(item) is dict and type(item.get("y")) is int,
            "row limit or label",
        )
        row = Numeric.model_validate(item)
        if dims is None:
            dims = len(row.x)
        require(
            len(row.x) == dims
            and all(math.isfinite(x) and abs(x) <= 100 for x in row.x),
            "bad features",
        )
        require(groups.setdefault(row.group, row.split) == row.split, "group leakage")
        key = tuple(round(x * 1e6) for x in row.x)
        if key in seen:
            require(not reject_repeated, "ambiguous source unit")
            require(
                seen[key] == (row.split, row.y, row.group, tuple(row.x)),
                "overlap or near duplicate",
            )
            continue
        seen[key] = (row.split, row.y, row.group, tuple(row.x))
        output.append([row.split, sha(row.group.encode()), row.x, row.y])
    require(output, "no data")
    return output


def event(e, pid, ns, kind, obj):
    e.db.execute(
        "INSERT INTO lab_history(scope,kind,id,version,status,digest,at) VALUES(?,?,?,?,?,?,?)",
        (
            ns,
            kind,
            obj["id"],
            obj["version"],
            obj["status"],
            obj.get("digest"),
            time.time(),
        ),
    )
    e.emit(
        "LAB_" + kind.upper(),
        source="lab",
        project=pid,
        payload={"status": obj["status"], "version": obj["version"]},
    )


def fetch(e, ns, kind, id, version):
    row = e.db.execute(
        "SELECT body FROM lab_objects WHERE scope=? AND kind=? AND id=? AND version=?",
        (ns, kind, id, version),
    ).fetchone()
    require(row, "unknown object")
    return json.loads(row[0])


def register(e, pid, ns, kind, obj):
    require(scope(e, pid) == ns, "project changed")
    check_version(e, ns, kind, obj["id"], obj["version"])
    e.db.execute(
        "INSERT INTO lab_objects VALUES(?,?,?,?,?,?)",
        (ns, kind, obj["id"], obj["version"], obj["digest"], encode(obj).decode()),
    )
    event(e, pid, ns, kind, obj)


def check_version(e, ns, kind, key, version):
    old = e.db.execute(
        "SELECT max(version) FROM lab_objects WHERE scope=? AND kind=? AND id=?",
        (ns, kind, key),
    ).fetchone()[0]
    require(version == (old or 0) + 1, "version conflict")


def permissions(obj):
    if obj["status"] == "READY" and time.time() >= obj["expires"]:
        obj = obj | {"status": "EXPIRED", "reason": "permission_expired"}
    return obj | {
        k: obj["status"] == "READY" and k in obj["purposes"] and k != "export"
        for k in ("train", "evaluate", "export")
    }


def ingest(e, meta, raw):
    started = time.monotonic_ns()
    ns = scope(e, meta.project)
    require(
        0 < len(raw) <= BOUND and sha(raw) == meta.source_sha256, "wrong fingerprint"
    )
    require(
        not SENSITIVE_PATTERN.search(encode(meta.model_dump())), "sensitive metadata"
    )
    rights = (
        meta.independent
        and meta.consent
        and time.time() < meta.expires
        and meta.restrictions == "local_only"
        and meta.origin != "unknown"
        and meta.author.lower() not in ("unknown", "openai", "kimi", "codex")
        and meta.ownership.lower() != "unknown"
        and (
            meta.license == "CC0-1.0"
            or (
                meta.license == "owner-grant"
                and meta.origin != "independent_open"
                and meta.ownership == meta.author
            )
        )
        and bool(set(meta.purposes) & {"train", "evaluate"})
    )
    data = []
    decoder = None
    reason = "unverified_rights"
    digest = meta.source_sha256
    if rights:
        try:
            extract = bool(
                meta.benchmark and meta.benchmark.target == "context_extract"
            )
            diagnostic = bool(meta.benchmark and meta.benchmark.target in DIAGNOSTICS)
            numeric, fmt = raw, meta.format
            if fmt == "parquet":
                from . import lab_parquet

                numeric, decoder = lab_parquet.decode(e, meta.project, raw)
                fmt = "jsonl"
            data = rows(
                numeric, fmt, meta.method, reject_repeated=extract or diagnostic
            )
            if diagnostic:
                from . import lab_diagnostics

                lab_diagnostics.validate(meta.benchmark, meta.method, data)
            if extract:
                from . import lab_extract

                require(
                    meta.method == "linear"
                    and set(meta.purposes) <= {"train", "evaluate"},
                    "offline only",
                )
                lab_extract.validate(data)
            if meta.benchmark:
                from . import lab_pilots

                lab_pilots.validate(meta.benchmark, meta.method, data)
            if "train" in meta.purposes:
                require(
                    {y for split, _, _, y in data if split == "train"} == {0, 1},
                    "needs both classes",
                )
            if meta.method == "rerank":
                labels = {}
                for _, group, _, y in data:
                    labels.setdefault(group, set()).add(y)
                require(all(g == {0, 1} for g in labels.values()), "unjudged group")
            encoded = encode(data)
            require(len(encoded) <= BOUND, "excess normalized data")
        except (
            ValueError,
            TypeError,
            KeyError,
            csv.Error,
            RecursionError,
            OverflowError,
        ):
            data = []
            reason = "invalid_data"
        else:
            digest = sha(encoded)
            reason = ""
    obj = meta.model_dump() | {
        "created": time.time(),
        "rows": len(data),
        "digest": digest,
        "status": "READY" if data else "QUARANTINED",
        "reason": reason,
        "splits": {
            s: sum(r[0] == s for r in data) for s in ("train", "validation", "test")
        },
    }
    if meta.benchmark is None:
        obj.pop("benchmark", None)
    with e.transaction():
        require(scope(e, meta.project) == ns, "project changed")
        check_version(e, ns, "dataset", meta.id, meta.version)
        if data and time.time() >= meta.expires:
            # Admission may have expired while parsing or waiting for the writer.
            data = []
            obj.update(
                rows=0,
                splits=dict.fromkeys(obj["splits"], 0),
                digest=meta.source_sha256,
                status="QUARANTINED",
                reason="permission_expired",
            )
        if data:
            if decoder is not None:
                obj["decoder"] = decoder
            if "train" in obj["purposes"]:
                from . import classifier_trial

                classifier_trial.expose(e, ns, obj, data)
            require(time.time() < meta.expires, "permission expired before storage")
            put(e.root, ns, encoded)
            obj["import_ns"] = time.monotonic_ns() - started
        register(e, meta.project, ns, "dataset", obj)
    return permissions(obj)


def revoke(e, pid, id, version, digest):
    with e.transaction():
        return _revoke(e, pid, scope(e, pid), id, version, digest)


async def request_revoke(e, pid, req, authorize):
    ns = scope(e, pid)
    async with bounded_writer(e):
        authorize()
        require(ns == scope(e, pid), "project changed")
        return _revoke(e, pid, ns, req.dataset, req.version, req.digest)


def _revoke(e, pid, ns, id, version, digest):
    obj = fetch(e, ns, "dataset", id, version)
    require(obj["digest"] == digest and obj["status"] != "REVOKED", "stale version")
    obj.update(status="REVOKED", reason="revoked", consent=False)
    e.db.execute(
        "UPDATE lab_objects SET body=? WHERE scope=? AND kind='dataset' AND id=? AND version=?",
        (encode(obj).decode(), ns, id, version),
    )
    event(e, pid, ns, "dataset", obj)
    return permissions(obj)


def allowed(e, job):
    pid = job["project"]
    ns = scope(e, pid)
    require(ns == job["scope"], "project changed")
    data = permissions(fetch(e, ns, "dataset", job["dataset"], job["version"]))
    require(
        data["train"]
        and data["evaluate"]
        and data["method"] == job["method"]
        and data["digest"] == job["digest"]
        and min(data["splits"].values()) > 0,
        "not eligible",
    )
    return data


def entries(e, ns, kind):
    return [
        json.loads(row[0])
        for row in e.db.execute(
            "SELECT body FROM lab_objects WHERE scope=? AND kind=? ORDER BY id,version DESC LIMIT 100",
            (ns, kind),
        )
    ]


def main():
    import argparse

    from .lab_parquet import Unavailable
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser(
        description="Offline owner import. Private numeric datasets only."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--attest-independent-rights", action="store_true", required=True
    )
    args = parser.parse_args()
    try:
        info = Manifest.model_validate(
            json.loads(regular(args.manifest, 8192), object_pairs_hook=unique)
        )
        result = ingest(Store(load()), info, regular(args.data))
        print(
            json.dumps({k: result[k] for k in ["status", "reason", "rows", "digest"]})
        )
    except Unavailable:
        parser.error(
            "Parquet decoder unavailable. Verify worker.lab_parquet and the local sandbox."
        )
    except Exception:  # noqa: BLE001 - never echo user data through the CLI
        parser.error("Rejected manifest, project, source or version")


if __name__ == "__main__":
    main()
