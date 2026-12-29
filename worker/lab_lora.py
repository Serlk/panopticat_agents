"""Validate the CPU adapter contract at admission, every epoch and final publication."""

import asyncio
import base64
import json
import math
import struct

from pydantic import Field

from . import lab_distill, routing, runtime
from . import lab_lora_data as data
from . import lab_lora_env as env
from . import lab_registry as reg
from .policy import Strict, require

FORMAT = "gpt2-lora-qv-v1"
METHODS = {"lora", "dpo", "distillation"}


class Config(Strict):
    base: data.Ref
    rank: int = Field(default=4, ge=1, le=16)
    last_layers: int = Field(default=1, ge=1, le=12)
    learning_rate: float = Field(default=0.01, gt=0, le=0.1, allow_inf_nan=False)
    accumulation: int = Field(default=4, ge=1, le=32)
    checkpointing: bool = True
    distillation: lab_distill.Options | None = None
    beta: float | None = Field(default=None, ge=0.01, le=1, allow_inf_nan=False)


def binding(e, ns, dataset):
    schema = data.dataset_schema(dataset["format"])
    meta = schema.model_validate({k: dataset[k] for k in schema.model_fields})
    require(dataset["method"] == data.method(meta), "wrong training objective")
    data.rights(meta)
    b = data.base(e, ns, dataset["base"])
    require(
        dataset["status"] == "READY"
        and dataset["project"] == b["project"]
        and b["architecture"]["tokenizer_sha256"] == dataset["tokenizer_sha256"],
        "incompatible base",
    )
    if isinstance(meta, data.DistillationDataset):
        lab_distill.verify(e, ns, meta, b)
    return b


def readiness(e, ns, dataset):
    try:
        b = binding(e, ns, dataset)
    except (ValueError, KeyError, TypeError, OSError):
        return "invalid_training_grants"
    try:
        if env.available() and reg.path_for(e.root, ns, b["digest"]).is_file():
            return ""
    except (ValueError, KeyError, TypeError, OSError):
        pass
    return "runtime_unavailable"


def check(e, t, *, pin=False):
    dataset = reg.allowed(e, t)
    if t["method"] not in METHODS:
        require(not t.get("adapter"), "unexpected adapter")
        return
    config = Config.model_validate(t["adapter"])
    require(
        (t["method"] == "dpo") == (config.beta is not None),
        "invalid preference coefficient",
    )
    opt = config.distillation
    require(
        (t["method"] == "distillation") == bool(opt), "invalid distillation contract"
    )
    b = binding(e, t["scope"], dataset)
    if opt:
        require(
            opt.teacher.model_dump() == dataset["teacher"]
            and opt.targets == dataset["targets"]
            and (opt.temperature is not None) == (opt.targets == "offline_logits"),
            "incompatible teacher or temperature",
        )
    arch = b["architecture"]
    require(
        config.base.model_dump() == dataset["base"]
        and config.rank <= arch["hidden"]
        and config.last_layers <= arch["layers"],
        "invalid adapter",
    )
    n = 4 * arch["hidden"] * config.rank * config.last_layers
    cfg = routing.execution(e, t)
    require(
        8 * ((4 * n + 2) // 3) + 4096 <= min(cfg.max_output_size, 1048576),
        "adapter too large",
    )
    require(
        min(1536, cfg.resource_limits.memory_mb)
        >= 600 + math.ceil(b["bytes"] / 1024**2),
        "insufficient memory",
    )
    identity = {
        "environment": env.stamp(),
        "parameters": n,
        "base_model": b["digest"],
        "binding": reg.sha(
            reg.encode([b, dataset, t["adapter"], t["epochs"], t["seed"]])
        ),
    }
    if pin:
        t.update(identity)
    else:
        require(all(t[k] == v for k, v in identity.items()), "training inputs changed")
    return arch


def validate(result, t, prev):
    require(
        set(result)
        == {"weights", "best", "stale", "best_loss", "metrics", "final", "history"},
        "bad result",
    )
    n = t["parameters"]
    for k in ("weights", "best"):
        buf = base64.b64decode(result[k], validate=True)
        require(
            len(buf) == 4 * n
            and all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", buf)),
            "invalid adapter",
        )
    history = result["history"]
    metrics = result["metrics"]
    keys = {
        "epoch",
        "loss",
        "validation_loss",
        "learning_rate",
        "steps",
        "target_tokens",
        "tokens_per_second",
        "samples_per_second",
        "seconds",
        "ram_mb",
    }
    require(
        set(history) == keys
        and history["epoch"] == t["epoch"] + 1
        and all(
            type(v) in (float, int) and math.isfinite(v) and v >= 0
            for v in [*history.values(), *metrics.values(), result["best_loss"]]
        ),
        "invalid measurements",
    )
    improved = not prev or history["validation_loss"] < prev["best_loss"] - 1e-8
    stale = 0 if improved else prev["stale"] + 1
    final = history["epoch"] == t["epochs"] or stale >= 4
    preference = t["method"] == "dpo"
    fields = (
        ("loss", "pair_accuracy", "pair_ties", "relative_wins", "relative_ties")
        if preference
        else ("loss", "token_accuracy", "teacher_forced_exact")
    )
    expected = {p + k for p in ("", "baseline_") for k in fields} if final else set()
    require(
        result["final"] is final
        and set(metrics) == expected
        and all(v <= 1 for k, v in metrics.items() if not k.endswith("loss"))
        and type(result["stale"]) is int
        and result["stale"] == stale
        and result["best_loss"]
        == (history["validation_loss"] if improved else prev["best_loss"])
        and result["best"] == (result["weights"] if improved else prev["best"]),
        "invalid selection",
    )

    if preference and final:
        require(
            math.isclose(metrics["baseline_loss"], math.log(2), abs_tol=1e-6)
            and metrics["baseline_relative_ties"] == 1
            and metrics["baseline_relative_wins"] == 0
            and all(
                metrics[p + a] + metrics[p + b] <= 1 + 1e-12
                for p in ("", "baseline_")
                for a, b in (
                    ("relative_wins", "relative_ties"),
                    ("pair_accuracy", "pair_ties"),
                )
            ),
            "invalid preference evidence",
        )


async def prepare(e, t):
    arch = check(e, t)
    path = reg.path_for(e.root, t["scope"], t["base_model"])
    await asyncio.to_thread(env.verify)
    await asyncio.to_thread(
        data.copy_base,
        path,
        t["base_model"],
        architecture=data.Architecture.model_validate(arch),
    )


async def epoch(e, t, rows, prev, admission):
    arch = check(e, t)
    cfg = routing.execution(e, t)
    cfg.resource_limits.memory_mb = min(1536, cfg.resource_limits.memory_mb)
    cfg.resource_limits.cpu_percent = min(100, cfg.resource_limits.cpu_percent)
    cfg._tools = ["python3"]
    path = reg.path_for(e.root, t["scope"], t["base_model"])
    req = reg.encode(
        {
            "method": t["method"],
            "base_sha256": t["base_model"],
            "arch": arch,
            "adapter": t["adapter"],
            "previous": prev,
            "epoch": t["epoch"] + 1,
            "epochs": t["epochs"],
            "seed": t["seed"],
            "rows": rows,
        }
    )
    argv = runtime.base(cfg) + [
        "--ro-bind",
        str(env.DRIVER),
        "/driver.py",
        "--ro-bind",
        str(env.RUNTIME / "packages"),
        "/runtime",
        "--ro-bind",
        str(path),
        "/base.safetensors",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "MKL_NUM_THREADS",
        "1",
        "/usr/bin/python3",
        "-I",
        "-S",
        "-B",
        "/driver.py",
    ]
    code, out, _ = await runtime.run(
        cfg,
        argv,
        req,
        min(cfg.max_output_size, 1048576),
        min(90, cfg.task_timeout),
        admission=admission,
    )
    if code in (71, 137, -9):
        raise MemoryError
    require(not code, "backend error")
    result = json.loads(out, object_pairs_hook=reg.unique)
    validate(result, t, prev)
    return result


def artifact(t, result):
    return {
        "format": FORMAT,
        "adapter": t["adapter"],
        "binding": t["binding"],
        "base": t["base_model"],
        "weights": result["best"],
    }
