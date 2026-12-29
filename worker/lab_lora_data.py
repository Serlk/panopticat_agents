"""Owner-only import of a frozen GPT-2 checkpoint and independently tokenized pairs."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from . import lab_registry as reg
from .policy import SENSITIVE_PATTERN, Strict, require

MAX_BASE = 512 * 1024**2
MAX_TOKENS = 65536
SCHEMA = "gpt2-f32-v1"


class Ref(Strict):
    id: reg.ID
    version: reg.Version
    digest: reg.Digest


class Architecture(Strict):
    hidden: int = Field(ge=4, le=768)
    layers: int = Field(ge=1, le=12)
    heads: int = Field(ge=1, le=16)
    vocab: int = Field(ge=4, le=65536)
    positions: int = Field(ge=4, le=1024)
    tokenizer_sha256: reg.Digest


class Provenance(Strict):
    schema_version: Literal[1]
    project: reg.ID
    id: reg.ID
    version: reg.Version
    source_sha256: reg.Digest
    origin: Literal["independent_owner", "independent_open"]
    author: reg.ID
    ownership: reg.ID
    license: reg.ID
    consent: bool
    independent: bool
    expires: int = Field(gt=0, lt=10**11)
    lineage: list[reg.Digest] = Field(min_length=1, max_length=32)
    confidentiality: Literal["private", "project"]
    restrictions: Literal["local_only"]
    retention: Literal["owner_managed"]


class Base(Provenance):
    format: Literal["gpt2-f32-v1"]
    architecture: Architecture
    architecture_reviewed: Literal[True]
    permits_fine_tuning: bool
    permits_evaluation: bool


class DatasetSource(Provenance):
    base: Ref
    tokenizer_sha256: reg.Digest
    purposes: list[Literal["train", "evaluate"]] = Field(min_length=2, max_length=2)
    privacy_reviewed: bool
    split_reviewed: bool


class Dataset(DatasetSource):
    format: Literal["token-pairs-jsonl-v1"]


class PreferenceDataset(DatasetSource):
    format: Literal["token-preferences-jsonl-v1"]
    preference_source: Literal["independent_human"]
    permits_preference_training: bool


class Holdout(Provenance):
    purposes: list[Literal["evaluate"]] = Field(min_length=1, max_length=1)
    privacy_reviewed: bool
    split_reviewed: bool


TargetMode = Literal["offline_response", "offline_logits"]


class DistillationDataset(DatasetSource):
    format: Literal["token-distillation-jsonl-v1"]
    training_source: Literal["local_teacher"]
    targets: TargetMode
    teacher: Ref
    holdout: Holdout
    permits_distillation: bool
    alignment_reviewed: bool
    safety_reviewed: bool


def method(meta):
    if isinstance(meta, DistillationDataset):
        return "distillation"
    return "dpo" if isinstance(meta, PreferenceDataset) else "lora"


def dataset_schema(format_name):
    return {
        "token-pairs-jsonl-v1": Dataset,
        "token-preferences-jsonl-v1": PreferenceDataset,
        "token-distillation-jsonl-v1": DistillationDataset,
    }[format_name]


Token = Annotated[int, Field(ge=0, lt=65536)]


class Prompt(Strict):
    split: Literal["train", "validation", "test"]
    group: reg.ID
    prompt: list[Token] = Field(min_length=1, max_length=255)


class Pair(Prompt):
    target: list[Token] = Field(min_length=1, max_length=255)


class Preference(Prompt):
    chosen: list[Token] = Field(min_length=1, max_length=255)
    rejected: list[Token] = Field(min_length=1, max_length=255)


def provenance(meta, *, model_weights=False):
    banned = {"unknown", "none", "openai", "codex", "kimi", "moonshot", "noassertion"}
    require(
        meta.consent
        and meta.independent
        and meta.expires > time.time()
        and all(x.lower() not in banned for x in (meta.author, meta.ownership))
        and (
            meta.license == "CC0-1.0"
            or (model_weights and meta.license in ("MIT", "Apache-2.0"))
            or (
                meta.license == "owner-grant"
                and meta.origin == "independent_owner"
                and meta.author == meta.ownership
            )
        )
        and not SENSITIVE_PATTERN.search(reg.encode(meta.model_dump())),
        "unverified rights",
    )


def rights(meta):
    provenance(meta, model_weights=isinstance(meta, Base))
    if isinstance(meta, Base):
        require(
            meta.permits_fine_tuning and meta.permits_evaluation, "base rights missing"
        )
    else:
        require(
            meta.privacy_reviewed
            and meta.split_reviewed
            and set(meta.purposes) == {"train", "evaluate"},
            "dataset review missing",
        )
        if isinstance(meta, PreferenceDataset):
            require(meta.permits_preference_training, "preference rights missing")


def expected(a):
    d = a.hidden
    require(d % a.heads == 0, "invalid heads")
    shapes = {
        "transformer.wte.weight": [a.vocab, d],
        "transformer.wpe.weight": [a.positions, d],
        "transformer.ln_f.weight": [d],
        "transformer.ln_f.bias": [d],
    }
    for i in range(a.layers):
        prefix = f"transformer.h.{i}."
        for name, weight, bias in [
            ("ln_1", [d], [d]),
            ("ln_2", [d], [d]),
            ("attn.c_attn", [d, 3 * d], [3 * d]),
            ("attn.c_proj", [d, d], [d]),
            ("mlp.c_fc", [d, 4 * d], [4 * d]),
            ("mlp.c_proj", [4 * d, d], [d]),
        ]:
            shapes[prefix + name + ".weight"] = weight
            shapes[prefix + name + ".bias"] = bias
    return shapes


def header(stream, size, a):
    import math

    n = int.from_bytes(stream.read(8), "little")
    require(0 < n <= 131072 and n % 8 == 0, "invalid header")
    data = json.loads(stream.read(n), object_pairs_hook=reg.unique)
    require(isinstance(data, dict), "invalid header")
    metadata = data.pop("__metadata__", {})
    require(metadata in ({}, {"format": "pt"}), "unexpected metadata")
    shapes = expected(a)
    require(data.keys() == shapes.keys(), "incompatible tensors")
    intervals = []
    for name, shape in shapes.items():
        field = data[name]
        require(
            isinstance(field, dict)
            and set(field) == {"shape", "dtype", "data_offsets"}
            and field["dtype"] == "F32"
            and field["shape"] == shape
            and all(type(x) is int for x in field["shape"]),
            "unexpected tensor",
        )
        start, end = field["data_offsets"]
        require(
            type(start) is int
            and type(end) is int
            and end - start == 4 * math.prod(shape),
            "invalid offsets",
        )
        intervals.append((start, end))
    offset = 0
    for start, end in sorted(intervals):
        require(start == offset, "invalid layout")
        offset = end
    require(offset + 8 + n == size, "size mismatch")


def copy_base(path, digest, *, architecture=None, target=None):
    """Stream large files. Only a pinned CAS path is ever visible to a training job."""
    from contextlib import ExitStack

    path = Path(path).absolute()
    require(path.resolve(strict=True) == path, "unsafe source")
    with ExitStack() as stack:
        src = stack.enter_context(
            os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
        )
        s = os.fstat(src.fileno())
        require(
            stat.S_ISREG(s.st_mode)
            and s.st_nlink == 1
            and not s.st_mode & 0o022
            and s.st_uid == os.getuid()
            and 0 < s.st_size <= MAX_BASE,
            "unsafe weights",
        )
        if architecture:
            header(src, s.st_size, architecture)
            src.seek(0)
        dest = None
        if target and not target.exists():
            require(
                shutil.disk_usage(target.parent).free > s.st_size + 64 * 1024**2,
                "low disk",
            )
            dest = stack.enter_context(tempfile.NamedTemporaryFile(dir=target.parent))
        h = hashlib.sha256()
        total = 0
        while part := src.read(1024**2):
            total += len(part)
            require(total <= s.st_size, "source changed")
            h.update(part)
            if dest:
                dest.write(part)
        require(total == s.st_size and h.hexdigest() == digest, "weight mismatch")
        if dest:
            dest.flush()
            os.fsync(dest.fileno())
            if architecture:
                dest.seek(0)
                header(dest, total, architecture)
            os.link(dest.name, target)
            directory = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        elif target:
            copy_base(target, digest, architecture=architecture)
    return total


def import_base(e, meta, path):
    rights(meta)
    ns = reg.scope(e, meta.project)
    reg.check_version(e, ns, "base", meta.id, meta.version)
    digest = meta.source_sha256
    size = copy_base(
        path,
        digest,
        architecture=meta.architecture,
        target=reg.path_for(e.root, ns, digest),
    )
    obj = meta.model_dump() | {
        "status": "READY",
        "created": time.time(),
        "digest": digest,
        "bytes": size,
    }
    with e.transaction():
        rights(meta)
        reg.register(e, meta.project, ns, "base", obj)
    return obj


def base(e, ns, ref):
    obj = reg.fetch(e, ns, "base", ref["id"], ref["version"])
    require(
        obj["status"] == "READY"
        and obj["digest"] == ref["digest"] == obj["source_sha256"],
        "invalid base",
    )
    source = Base.model_validate({k: obj[k] for k in Base.model_fields})
    rights(source)
    return obj


def pairs(raw, a, *, preference=False, evaluation_only=False):
    rows = []
    groups = {}
    prefixes = set()
    sequences = set()
    spans = {}
    total = 0
    schema = Preference if preference else Pair
    require(not SENSITIVE_PATTERN.search(raw) and b"@" not in raw, "sensitive data")
    for line in raw.splitlines():
        p = schema.model_validate(json.loads(line, object_pairs_hook=reg.unique))
        require(len(rows) < 2048, "pair limit")
        require(groups.setdefault(p.group, p.split) == p.split, "group leakage")
        prefix = tuple(p.prompt)
        require(prefix not in prefixes, "duplicate prompt")
        prefixes.add(prefix)
        targets = [p.chosen, p.rejected] if preference else [p.target]
        for target in targets:
            seq = p.prompt + target
            total += len(seq)
            require(
                total <= MAX_TOKENS
                and max(seq) < a["vocab"]
                and len(seq) <= min(256, a["positions"]),
                "token limit",
            )
            # One namespace across both roles also rejects ties and shifted boundaries.
            require(tuple(seq) not in sequences, "duplicate sequence")
            sequences.add(tuple(seq))
            for i in range(len(seq) - 11):
                span = tuple(seq[i : i + 12])
                require(spans.setdefault(span, p.split) == p.split, "overlap")
        rows.append([p.split, reg.sha(p.group.encode()), p.prompt, *targets])
    expected_splits = {"test"} if evaluation_only else {"train", "validation", "test"}
    require({r[0] for r in rows} == expected_splits, "missing split")
    return rows


def import_data(e, meta, raw, *, holdout=None):
    started = time.monotonic_ns()
    from . import lab_distill

    distilling = isinstance(meta, DistillationDataset)
    require(distilling == (holdout is not None), "separate holdout required")
    if distilling:
        require(
            0 < len(holdout) <= reg.BOUND
            and reg.sha(holdout) == meta.holdout.source_sha256,
            "holdout fingerprint",
        )
    require(type(meta) is dataset_schema(meta.format), "invalid dataset format")
    preference = isinstance(meta, PreferenceDataset)
    ns = reg.scope(e, meta.project)
    require(
        0 < len(raw) <= reg.BOUND and reg.sha(raw) == meta.source_sha256,
        "wrong fingerprint",
    )
    require(
        not SENSITIVE_PATTERN.search(reg.encode(meta.model_dump())), "unsafe metadata"
    )
    reg.check_version(e, ns, "dataset", meta.id, meta.version)
    obj = meta.model_dump() | {
        "created": time.time(),
        "method": method(meta),
        "status": "QUARANTINED",
        "digest": meta.source_sha256,
        "rows": 0,
        "reason": "invalid_data_or_rights",
        "splits": {},
    }
    try:
        rights(meta)
        b = base(e, ns, obj["base"])
        require(
            meta.tokenizer_sha256 == b["architecture"]["tokenizer_sha256"]
            and not set(meta.lineage + [meta.source_sha256])
            & set(b["lineage"] + [b["digest"]]),
            "incompatible inputs",
        )
        if distilling:
            lab_distill.verify(e, ns, meta, b)
            data = lab_distill.rows(raw, holdout, meta, b["architecture"])
        else:
            data = pairs(raw, b["architecture"], preference=preference)
        encoded = reg.encode(data)
        require(len(encoded) <= reg.BOUND, "oversized data")
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        pass
    else:
        obj.update(
            status="READY",
            reason="",
            rows=len(data),
            digest=reg.sha(encoded),
            splits={
                k: sum(r[0] == k for r in data) for k in ("train", "validation", "test")
            },
        )
    with e.lock("lab-measurement", shared=True), e.transaction():
        e.assert_current()
        require(reg.scope(e, meta.project) == ns, "project changed")
        if obj["status"] == "READY":
            from . import adapter_data

            rights(meta)
            current = base(e, ns, obj["base"])
            if distilling:
                lab_distill.verify(e, ns, meta, current)
            reg.check_version(e, ns, "dataset", obj["id"], obj["version"])
            adapter_data.expose(e, ns, obj, data)
            rights(meta)
            require(reg.put(e.root, ns, encoded) == obj["digest"], "dataset changed")
            obj["import_ns"] = time.monotonic_ns() - started
        reg.register(e, meta.project, ns, "dataset", obj)
    return obj


def revoke_base(e, pid, ref):
    ns = reg.scope(e, pid)
    with e.transaction():
        obj = reg.fetch(e, ns, "base", ref.id, ref.version)
        require(obj["digest"] == ref.digest and obj["status"] == "READY", "stale base")
        obj.update(status="REVOKED", consent=False)
        e.db.execute(
            "UPDATE lab_objects SET body=? WHERE scope=? AND kind='base' AND id=? AND version=?",
            (reg.encode(obj).decode(), ns, ref.id, ref.version),
        )
        reg.event(e, pid, ns, "base", obj)


def main():
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["base", "dataset", "revoke-base"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--attest-independent-rights", action="store_true")
    args = parser.parse_args()
    try:
        meta = json.loads(
            reg.regular(args.manifest, 8192), object_pairs_hook=reg.unique
        )
        store = Store(load())
        if args.action == "revoke-base":
            m = Base.model_validate(meta)
            revoke_base(
                store,
                m.project,
                Ref(id=m.id, version=m.version, digest=m.source_sha256),
            )
            return
        require(args.attest_independent_rights and args.source, "rights required")
        obj = (
            import_base(store, Base.model_validate(meta), args.source)
            if args.action == "base"
            else import_data(
                store,
                dataset_schema(meta["format"]).model_validate(meta),
                reg.regular(args.source),
            )
        )
        print(json.dumps({k: obj[k] for k in ("id", "version", "digest", "status")}))
    except Exception:  # noqa: BLE001 - never echo material
        parser.error("Rejected manifest, project, source or rights")


if __name__ == "__main__":
    main()
