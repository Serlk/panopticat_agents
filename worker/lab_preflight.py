"""Offline sizing and provenance review for unimplemented Lab backends."""

import argparse
import json
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from . import lab_registry as reg
from .policy import SENSITIVE_PATTERN, Strict, require

MIB = 1024**2
Size = Annotated[int, Field(ge=1, le=10**12)]
Count = Annotated[int, Field(ge=1, le=10**8)]
Method = Literal["lora", "qlora", "sft", "dpo", "distillation"]


class Artifact(Strict):
    digest: reg.Digest
    owner: reg.ID
    license: reg.ID
    local_only: bool
    consent: bool
    expires: int = Field(gt=0, lt=10**11)

    def has_rights(self, now):
        return (
            self.local_only
            and self.consent
            and now < self.expires
            and self.license.lower() not in {"unknown", "none", "noassertion"}
        )


class Dataset(Artifact):
    source: Literal["independent_owner", "independent_open", "local_teacher", "unknown"]
    format: Literal["supervised_pairs", "preference_pairs", "teacher_targets"]
    purposes: list[Literal["train", "evaluate"]] = Field(min_length=1, max_length=2)
    lineage: list[reg.Digest] = Field(min_length=1, max_length=32)
    rows: Count
    groups: Count


class Model(Artifact):
    format: Literal["safetensors"]
    permits_fine_tuning: bool
    parameters: Size
    layers: int = Field(ge=1, le=512)
    hidden: int = Field(ge=1, le=131072)


class Teacher(Artifact):
    permits_distillation: bool
    source: Literal["local", "unknown"]
    targets: Literal["offline_response", "offline_logits"]


class Capacity(Strict):
    vram_available_mib: Count | None = None
    ram_available_mib: Count | None = None
    disk_available_mib: Count | None = None
    runtime_compatibility: Literal["unknown", "incompatible", "owner_verified"]
    quantization_compatibility: Literal["unknown", "incompatible", "owner_verified"] = (
        "unknown"
    )


class Plan(Strict):
    schema_version: Literal[1]
    method: Method
    model: Model
    training: Dataset
    holdout: Dataset
    teacher: Teacher | None = None
    context: int = Field(ge=1, le=131072)
    microbatch: int = Field(ge=1, le=256)
    trainable_parameters: Size
    precision: Literal["fp16", "bf16"]
    retain_checkpoints: int = Field(ge=1, le=10)
    capacity: Capacity


def mib(byte_count):
    return (byte_count + MIB - 1) // MIB


def inspect(plan, *, attested, now=None):
    now = time.time() if now is None else now
    model, training, holdout = plan.model, plan.training, plan.holdout
    teacher = plan.teacher
    blockers = []

    def check(ok, reason):
        if not ok:
            blockers.append(reason)

    check(attested, "rights_attestation_missing")
    check(
        model.has_rights(now) and model.permits_fine_tuning, "model_rights_unverified"
    )
    check(
        training.has_rights(now) and "train" in training.purposes,
        "training_rights_unverified",
    )
    check(
        holdout.has_rights(now)
        and holdout.purposes == ["evaluate"]
        and holdout.source in {"independent_owner", "independent_open"},
        "holdout_rights_unverified",
    )
    check(
        not ({training.digest, *training.lineage} & {holdout.digest, *holdout.lineage}),
        "overlapping_lineage",
    )
    check(
        training.rows >= training.groups and holdout.rows >= holdout.groups >= 2,
        "insufficient_independent_groups",
    )
    expected_format = {
        "dpo": "preference_pairs",
        "distillation": "teacher_targets",
    }.get(plan.method, "supervised_pairs")
    check(training.format == expected_format, "incompatible_training_format")
    check(
        holdout.format
        == ("preference_pairs" if plan.method == "dpo" else "supervised_pairs"),
        "incompatible_holdout_format",
    )
    if plan.method == "distillation":
        check(
            teacher is not None
            and teacher.source == "local"
            and teacher.has_rights(now)
            and teacher.permits_distillation
            and training.source == "local_teacher"
            and teacher.digest in training.lineage,
            "teacher_rights_or_lineage_unverified",
        )
    else:
        check(
            teacher is None
            and training.source in {"independent_owner", "independent_open"},
            "unexpected_teacher_or_training_origin",
        )

    trainable = plan.trainable_parameters
    check(
        trainable == model.parameters
        if plan.method == "sft"
        else trainable <= model.parameters,
        "invalid_trainable_parameter_count",
    )
    if plan.method in {"lora", "qlora"}:
        check(trainable < model.parameters, "adapter_parameters_not_separate")

    # Baseline planning assumptions. Kernel/workspace peaks and logits are not measured here.
    base = 2 * model.parameters
    if plan.method == "qlora":
        base = (model.parameters + 1) // 2 + 2 * trainable
    elif plan.method == "dpo":
        base *= 2  # Separate frozen reference of the same size in this estimate.
    gradients = 2 * trainable
    optimizer = 12 * trainable  # 4-byte master weights plus two 4-byte Adam moments.
    activations = 2 * model.layers * model.hidden * plan.context * plan.microbatch
    subtotal = base + gradients + optimizer + activations
    budget = {
        "vram": mib((subtotal * 5 + 3) // 4),
        "ram": mib(2 * model.parameters + optimizer),
        "disk": mib(
            2 * model.parameters + plan.retain_checkpoints * (2 * trainable + optimizer)
        ),
    }
    for kind, needed in budget.items():
        available = getattr(plan.capacity, kind + "_available_mib")
        check(
            available is not None and available >= needed, kind + "_budget_unverified"
        )
    check(plan.capacity.runtime_compatibility == "owner_verified", "runtime_unverified")
    if plan.method == "qlora":
        check(
            plan.capacity.quantization_compatibility == "owner_verified",
            "quantization_runtime_unverified",
        )
    return {
        "status": "BLOCKED" if blockers else "PLAN_REVIEW_REQUIRED",
        "execution_supported": False,
        "execution_authorized": False,
        "method": plan.method,
        "blockers": blockers,
        "estimate": {
            "measured": False,
            "weights_mib": mib(base),
            "gradients_mib": mib(gradients),
            "optimizer_mib": mib(optimizer),
            "activation_proxy_mib": mib(activations),
            "planning_budget_mib": budget,
            "peak_memory_mib": None,
            "throughput_tokens_per_second": None,
        },
    }


def inspect_node(e, node, plan, *, attested, expected_fingerprint=None):
    """Constrain the operator's plan by observed capacity. Never issue an execution grant."""
    from . import lab_inventory

    report = lab_inventory.snapshot(e, node)
    result = inspect(plan, attested=attested)
    result["node"] = {
        k: report.get(k)
        for k in ("id", "status", "fingerprint", "probe", "observed_at")
    }
    result["blockers"].extend(report["blockers"])
    if expected_fingerprint and expected_fingerprint != report.get("fingerprint"):
        result["blockers"].append("environment_changed")
    if report["status"] == "OBSERVED":
        inv = report["inventory"]
        gpu = inv["gpus"][0] if len(inv["gpus"]) == 1 else {}
        free = None
        if gpu.get("vram_mib") is not None and gpu.get("used_mib") is not None:
            free = max(0, gpu["vram_mib"] - gpu["used_mib"])
        resources = {"vram": free, "ram": inv["free_mib"], "disk": inv["disk_mib"]}
        result["observed_mib"] = resources
        for kind, budget in result["estimate"]["planning_budget_mib"].items():
            if resources[kind] is None or resources[kind] < budget:
                result["blockers"].append(
                    "observed_" + kind + "_insufficient_or_unknown"
                )
    result["status"] = "BLOCKED"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--attest-independent-rights", action="store_true")
    parser.add_argument("--node", metavar="compute-NN")
    parser.add_argument("--expect-environment", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        raw = reg.regular(args.plan, 64 * 1024)
        require(not SENSITIVE_PATTERN.search(raw), "sensitive metadata")
        plan = Plan.model_validate(json.loads(raw, object_pairs_hook=reg.unique))
    except (ValueError, OSError, RuntimeError, RecursionError):
        parser.error("invalid plan metadata or inaccessible file")
    if args.node:
        from .policy import load
        from .store import Store

        try:
            result = inspect_node(
                Store(load()),
                args.node,
                plan,
                attested=args.attest_independent_rights,
                expected_fingerprint=args.expect_environment,
            )
        except (ValueError, OSError, RuntimeError):
            parser.error("unavailable inventory")
    elif args.expect_environment:
        parser.error("--expect-environment requires --node")
    else:
        result = inspect(plan, attested=args.attest_independent_rights)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return int(result["status"] == "BLOCKED")


if __name__ == "__main__":
    raise SystemExit(main())
