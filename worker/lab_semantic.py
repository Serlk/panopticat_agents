"""Owner-only rehearsal of encoder dataset provenance. Never reads example contents."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from . import lab_lora_data as data
from . import lab_registry as reg
from .policy import Strict, require


class Manifest(data.Provenance):
    format: Literal["embedding-digests-v1"]
    purposes: list[Literal["train", "evaluate"]]
    privacy_reviewed: bool
    split_reviewed: bool
    related_sources_grouped: bool
    rights_verified: bool
    negatives_verified: bool
    domain: reg.ID
    model_sha256: reg.Digest
    tokenizer_sha256: reg.Digest


class Link(Strict):
    split: Literal["train", "validation", "test"]
    group: reg.Digest
    kind: Literal[
        "query-document",
        "query-triplet",
        "anchor-triplet",
        "task-category",
        "task-skill",
        "error-family",
        "symbol-document",
    ]
    anchor: reg.Digest
    positive: reg.Digest
    negative: reg.Digest | None = None


def validate(meta, raw):
    data.rights(meta)
    require(
        meta.rights_verified
        and meta.related_sources_grouped
        and len(meta.purposes) == 2,
        "review missing",
    )
    require(
        0 < len(raw) <= reg.BOUND and reg.sha(raw) == meta.source_sha256,
        "wrong fingerprint",
    )
    ownership = {}
    pairs = set()
    positives = set()
    negatives = set()
    kinds = Counter()
    counts = Counter()
    for line in raw.splitlines():
        require(0 < len(line) <= 1024, "invalid row")
        row = Link.model_validate(json.loads(line, object_pairs_hook=reg.unique))
        require(
            (row.negative is not None) == row.kind.endswith("triplet"),
            "unexpected negative",
        )
        require(row.negative is None or meta.negatives_verified, "unreviewed negative")
        require(len({row.positive, row.anchor, row.negative}) == 3, "invalid labels")
        key = (row.anchor, row.positive, row.negative)
        require(key not in pairs, "duplicate")
        pairs.add(key)
        positives.add(key[:2])
        if row.negative:
            negatives.add((row.anchor, row.negative))
        # Category targets may be shared. The labelled input and source family may not.
        targets = (
            []
            if row.kind in ("task-category", "task-skill", "error-family")
            else [row.positive, row.negative]
        )
        for h in (row.group, row.anchor, *targets):
            if h:
                require(
                    ownership.setdefault(h, row.split) == row.split, "split leakage"
                )
        kinds[row.kind] += 1
        counts[row.split] += 1
    require(
        not positives.intersection(negatives) and len(counts) == 3,
        "conflicting labels or missing split",
    )
    return {
        "schema": 1,
        "splits": dict(counts),
        "formats": dict(kinds),
        "input_sha256": meta.source_sha256,
        "manifest_sha256": reg.sha(reg.encode(meta.model_dump())),
        "training_authorized": False,
    }


def record(store, meta, raw):
    ns = reg.scope(store, meta.project)
    receipt = validate(meta, raw)
    with store.transaction():
        reg.check_version(store, ns, "embedding_preflight", meta.id, meta.version)
        receipt["digest"] = reg.put(store.root, ns, reg.encode(receipt))
        obj = {**meta.model_dump(), **receipt, "status": "PREFLIGHT_ONLY"}
        reg.register(store, meta.project, ns, "embedding_preflight", obj)
    return receipt


def main():
    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser(
        description="Check owner-supplied digest references only"
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    try:
        meta = Manifest.model_validate(
            json.loads(reg.regular(args.manifest, 8192), object_pairs_hook=reg.unique)
        )
        raw = reg.regular(args.references)
        if args.record:
            store = Store(load())
            with store.lock("orchestrator"):
                result = record(store, meta, raw)
        else:
            result = validate(meta, raw)
        print(json.dumps(result))
    except (
        ValueError,
        OSError,
        RuntimeError,
        TypeError,
        RecursionError,
        OverflowError,
    ):
        parser.error("Rejected provenance, format, duplicate, scope or split")


if __name__ == "__main__":
    main()
