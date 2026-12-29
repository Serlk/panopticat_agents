"""Private, evaluation-only controls for the offline adapter trial."""

import hashlib
import json
import struct
from typing import Literal

from . import lab_lora_data as data
from . import lab_registry as reg
from .lab_trials import claim
from .policy import require

FORMAT = "token-control-jsonl-v1"
SEEN = "lora-development"
UNCERTAIN = "lora1:legacy-unknown"
TRAIN_FORMATS = (
    "token-pairs-jsonl-v1",
    "token-distillation-jsonl-v1",
    "token-preferences-jsonl-v1",
)


class Control(data.Holdout):
    format: Literal["token-control-jsonl-v1"]
    base: data.Ref
    tokenizer_sha256: reg.Digest
    task_spec_sha256: reg.Digest


def authorize(meta, b):
    data.provenance(meta)
    require(
        meta.split_reviewed
        and meta.privacy_reviewed
        and b["project"] == meta.project
        and b["id"] == meta.base.id
        and b["version"] == meta.base.version
        and b["digest"] == meta.base.digest
        and b["architecture"]["tokenizer_sha256"] == meta.tokenizer_sha256
        and not {meta.source_sha256, *meta.lineage}.intersection(
            [b["digest"], *b["lineage"]]
        ),
        "incompatible control",
    )


def validate(rows, arch):
    require(
        0 < len(rows) <= 256
        and sum(len(r[3]) for r in rows) <= 2048
        and all(
            r[0] == "test"
            and len(r) == 4
            and len(r[3]) <= 64
            and len(r[2]) + len(r[3]) <= min(arch["positions"], 256)
            for r in rows
        ),
        "control exceeds scoring budget",
    )


def tags(ns, obj, rows):
    """Match normalized prompts, labels across shifted splits and common spans."""

    def token(kind, value):
        return "lora1:" + reg.sha(reg.encode([ns, kind, value]))

    sources = [obj]
    if obj.get("holdout"):
        sources.append(obj["holdout"])
    out = {
        token("source", x) for s in sources for x in [s["source_sha256"], *s["lineage"]]
    }
    out.add(token("content", obj["digest"]))
    for _, group, prompt, target, *extra in rows:
        out.add(token("group", group))
        out.add(token("prompt", prompt))
        for suffix in [target, *extra] if obj["method"] == "dpo" else [target]:
            seq = prompt + suffix
            out.add(token("sequence", seq))
            # Supervised prefix + next token, including shifted boundaries.
            # Hash incrementally so the work is linear in the sequence length.
            prefix = hashlib.sha256(reg.encode([ns, "step"]))
            prefix.update(struct.pack(f">{len(prompt)}H", *prompt))
            for value in suffix:
                prefix.update(struct.pack(">H", value))
                out.add("lora1:" + prefix.hexdigest())
            out.update(token("span", seq[i : i + 12]) for i in range(len(seq) - 11))
    return sorted(out)


def marker(ns, obj):
    return "lora1:seen:" + reg.sha(reg.encode(tags(ns, obj, [])))


def expose(e, ns, obj, rows):
    claim(e, ns, [*tags(ns, obj, rows), marker(ns, obj)], SEEN)


def backfill(e, ns, dest):
    """Cover imports made before overlap tagging, without reopening revoked files."""
    remaining = 64 * 1024 * 1024
    pending = 0
    for (body,) in e.db.execute(
        """SELECT body FROM lab_objects WHERE scope=? AND kind='dataset'
            AND json_extract(body,'$.format') IN (?,?,?) AND json_extract(body,'$.rows')>0""",
        (ns, *TRAIN_FORMATS),
    ):
        d = json.loads(body)
        if e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=? AND trial=?",
            (ns, marker(ns, d), SEEN),
        ).fetchone():
            continue
        pending += 1
        require(pending <= 512, "legacy review required")
        from . import lab_lora

        lab_lora.binding(e, ns, d)
        raw = reg.read(e.root, ns, d["digest"])
        remaining -= len(raw)
        require(remaining >= 0, "legacy review required")
        expose(dest, ns, d, json.loads(raw))


def preserve_history(e, dest):
    for (ns,) in e.db.execute(
        "SELECT DISTINCT scope FROM lab_objects WHERE kind='dataset' AND json_extract(body,'$.format') IN (?,?,?)",
        TRAIN_FORMATS,
    ):
        try:
            backfill(e, ns, dest)
        except (ValueError, TypeError, OSError, KeyError, IndexError, RecursionError):
            claim(dest, ns, [UNCERTAIN], SEEN)


def reserve(e, ns, obj, rows, key):
    require(
        not e.db.execute(
            "SELECT 1 FROM lab_holdouts WHERE scope=? AND tag=?", (ns, UNCERTAIN)
        ).fetchone(),
        "legacy review required",
    )
    backfill(e, ns, e)
    claims = tags(ns, obj, rows)
    claim(e, ns, claims, key, exclusive=True)
    return reg.sha(reg.encode(claims))


def verify(e, ns, plan):
    rows = e.db.execute(
        "SELECT tag FROM lab_holdouts WHERE scope=? AND trial=? AND tag GLOB 'lora1:*' ORDER BY tag",
        (ns, plan["id"]),
    )
    require(
        reg.sha(reg.encode([r[0] for r in rows])) == plan["claims"],
        "missing reservation",
    )
