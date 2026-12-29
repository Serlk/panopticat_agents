"""Owner-imported, local-only teacher contracts. Never execute or retain teacher weights."""

import argparse
import base64
import hashlib
import json
import math
import os
import stat
import struct
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import lab_lora_data as data
from . import lab_registry as reg
from .policy import SENSITIVE_PATTERN, Strict, require

CELL_LIMIT = 524288


class Teacher(data.Provenance):
    source: Literal["local"]
    tokenizer_sha256: reg.Digest
    vocab: int = Field(ge=4, le=65536)
    permits_distillation: bool
    terms_sha256: reg.Digest
    permitted_targets: list[data.TargetMode] = Field(min_length=1, max_length=2)
    no_cloud_derivatives: bool


class Options(Strict):
    teacher: data.Ref
    targets: data.TargetMode
    temperature: float | None = Field(default=None, ge=0.25, le=10, allow_inf_nan=False)


class Dense(data.Pair):
    logits_f32le: str = Field(min_length=1, max_length=reg.BOUND)


def authorize(meta):
    data.provenance(meta, model_weights=True)
    require(
        meta.permits_distillation
        and meta.no_cloud_derivatives
        and len(set(meta.permitted_targets)) == len(meta.permitted_targets)
        and meta.terms_sha256 != meta.source_sha256,
        "teacher terms missing",
    )


def verify_weights(path, expected):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path, "unsafe source")
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        st = os.fstat(stream.fileno())
        require(
            stat.S_ISREG(st.st_mode)
            and st.st_uid == os.getuid()
            and st.st_nlink == 1
            and not st.st_mode & 0o022
            and 0 < st.st_size <= 16 * 1024**3,
            "unsafe weights",
        )
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
        require(
            digest == expected
            and (st.st_size, st.st_ctime_ns) == (after.st_size, after.st_ctime_ns),
            "teacher changed",
        )


def register(e, meta, weights, terms):
    ns = reg.scope(e, meta.project)
    authorize(meta)
    reg.check_version(e, ns, "teacher", meta.id, meta.version)
    require(reg.sha(reg.regular(terms)) == meta.terms_sha256, "wrong terms")
    verify_weights(weights, meta.source_sha256)
    body = meta.model_dump()
    digest = reg.put(e.root, ns, reg.encode(body))
    obj = body | {"digest": digest, "status": "READY", "created": time.time()}
    with e.transaction():
        authorize(meta)
        reg.register(e, meta.project, ns, "teacher", obj)
    return obj


def revoke(e, pid, ref):
    ns = reg.scope(e, pid)
    with e.transaction():
        obj = reg.fetch(e, ns, "teacher", ref.id, ref.version)
        require(
            obj["digest"] == ref.digest
            and obj["status"] == "READY"
            and obj["project"] == pid,
            "stale teacher",
        )
        obj.update(status="REVOKED", consent=False)
        e.db.execute(
            "UPDATE lab_objects SET body=? WHERE scope=? AND kind='teacher' AND id=? AND version=?",
            (reg.encode(obj).decode(), ns, ref.id, ref.version),
        )
        reg.event(e, pid, ns, "teacher", obj)


def resolve(e, ns, ref):
    record = reg.fetch(e, ns, "teacher", ref.id, ref.version)
    require(
        record["status"] == "READY" and record["digest"] == ref.digest,
        "inactive teacher",
    )
    teacher = Teacher.model_validate({k: record[k] for k in Teacher.model_fields})
    require(
        teacher.id == ref.id
        and teacher.version == ref.version
        and reg.encode(teacher.model_dump()) == reg.read(e.root, ns, ref.digest),
        "teacher changed",
    )
    authorize(teacher)
    return teacher


def summary(e, ns, obj):
    row = {
        k: obj[k]
        for k in (
            "id",
            "version",
            "digest",
            "status",
            "expires",
            "license",
            "vocab",
            "permitted_targets",
        )
    }
    if row["status"] == "READY":
        if row["expires"] <= time.time():
            row["status"] = "EXPIRED"
        else:
            try:
                resolve(
                    e,
                    ns,
                    data.Ref(
                        id=row["id"], version=row["version"], digest=row["digest"]
                    ),
                )
            except (ValueError, TypeError, KeyError, OSError):
                row["status"] = "BLOCKED"
    return row


def verify(e, ns, meta, student):
    ref = meta.teacher
    teacher = resolve(e, ns, ref)
    test = meta.holdout
    data.provenance(test)
    require(
        meta.permits_distillation
        and meta.alignment_reviewed
        and meta.safety_reviewed
        and test.privacy_reviewed
        and test.split_reviewed
        and teacher.project == test.project == meta.project == student["project"]
        and meta.targets in teacher.permitted_targets
        and teacher.source_sha256 in meta.lineage
        and ref.digest in meta.lineage
        and teacher.tokenizer_sha256
        == meta.tokenizer_sha256
        == student["architecture"]["tokenizer_sha256"]
        and teacher.vocab == student["architecture"]["vocab"],
        "incompatible distillation",
    )
    training = {
        *teacher.lineage,
        teacher.source_sha256,
        ref.digest,
        *meta.lineage,
        meta.source_sha256,
    }
    evaluation = {test.source_sha256, *test.lineage}
    base = {student["digest"], *student["lineage"]}
    require(
        not (training & evaluation or (training | evaluation) & base)
        and meta.source_sha256 != teacher.source_sha256,
        "overlapping provenance",
    )


def rows(raw, holdout, meta, arch):
    require(
        len(raw) + len(holdout) <= reg.BOUND
        and not SENSITIVE_PATTERN.search(raw)
        and b"@" not in raw,
        "invalid targets",
    )
    dense = meta.targets == "offline_logits"
    schema = Dense if dense else data.Pair
    normalized = []
    soft = []
    cells = 0
    for line in raw.splitlines():
        p = schema.model_validate(json.loads(line, object_pairs_hook=reg.unique))
        require(p.split == "train" and len(normalized) < 2048, "training split")
        if dense:
            n = len(p.target) * arch["vocab"]
            cells += n
            require(
                cells <= CELL_LIMIT and len(p.logits_f32le) == 4 * ((4 * n + 2) // 3),
                "logit size",
            )
            buf = base64.b64decode(p.logits_f32le, validate=True)
            require(
                len(buf) == 4 * n
                and all(
                    math.isfinite(x) and abs(x) <= 10000
                    for (x,) in struct.iter_unpack("<f", buf)
                ),
                "invalid logits",
            )
            soft.append(p.logits_f32le)
        normalized.append(reg.encode(p.model_dump(exclude={"logits_f32le"})))
    # Reuse the same duplicate/group/span checks over both independent files.
    combined = data.pairs(b"\n".join(normalized) + b"\n" + holdout, arch)
    require(
        normalized and all(r[0] != "train" for r in combined[len(normalized) :]),
        "holdout split",
    )
    if dense:
        for row, logits in zip(combined[: len(soft)], soft, strict=True):
            row.append(logits)
    return combined


def main():
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("teacher", "dataset", "revoke-teacher"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument(
        "evidence", type=Path, nargs="?", help="Teacher terms or independent holdout"
    )
    parser.add_argument("--attest-independent-rights", action="store_true")
    args = parser.parse_args()
    try:
        body = json.loads(
            reg.regular(args.manifest, 16384), object_pairs_hook=reg.unique
        )
        store = Store(load())
        if args.action == "revoke-teacher":
            m = Teacher.model_validate(body)
            revoke(
                store,
                m.project,
                data.Ref(
                    id=m.id,
                    version=m.version,
                    digest=reg.sha(reg.encode(m.model_dump())),
                ),
            )
            return
        require(
            args.source and args.evidence and args.attest_independent_rights,
            "missing inputs",
        )
        if args.action == "teacher":
            obj = register(
                store, Teacher.model_validate(body), args.source, args.evidence
            )
        else:
            obj = data.import_data(
                store,
                data.DistillationDataset.model_validate(body),
                reg.regular(args.source),
                holdout=reg.regular(args.evidence),
            )
        print(json.dumps({k: obj[k] for k in ("id", "version", "digest", "status")}))
    except Exception:  # noqa: BLE001 - never echo material
        parser.error("Rejected manifest, project, source or rights")


if __name__ == "__main__":
    main()
