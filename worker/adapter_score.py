"""Read-only GPT-2 evaluation driver. Isolated process, aggregate output only."""

import base64
import hashlib
import json
import math
import struct
import sys
import time

sys.path.insert(0, "/runtime")
import safetensors
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def check(ok):
    if not ok:
        raise ValueError("invalid input")


def peak():
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                _, size, unit = line.split()
                if unit == "kB":
                    return int(size) * 1024
    return None


@torch.inference_mode()
def measure(req):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check(
        torch.__version__ == "2.16.0+cpu"
        and safetensors.__version__ == "0.8.0"
        and not torch.version.cuda
        and not torch.version.hip
    )
    with open("/base.safetensors", "rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == req["base"])
    weights = load_file("/base.safetensors", device="cpu")
    check(
        all(
            v.dtype == torch.float32 and bool(torch.isfinite(v).all())
            for v in weights.values()
        )
    )
    arch = req["arch"]
    d, h, layers = arch["hidden"], arch["heads"], arch["layers"]
    depth, rank = req["depth"], req["rank"]
    raw = base64.b64decode(req["weights"], validate=True)
    adapter = torch.tensor(struct.unpack(f"<{4 * d * depth * rank}f", raw)).view(
        depth, 2, 2, d, rank
    )
    check(bool(torch.isfinite(adapter).all()))
    embeddings = weights["transformer.wte.weight"]

    # Independent inference implementation of the frozen Q/V training contract.
    def forward(tokens, adapted, last):
        x = (
            embeddings[torch.tensor(tokens)]
            + weights["transformer.wpe.weight"][: len(tokens)]
        )

        def norm(y, key):
            return F.layer_norm(
                y, (d,), weights[key + ".weight"], weights[key + ".bias"], 1e-5
            )

        def project(y, key):
            return torch.addmm(weights[key + ".bias"], y, weights[key + ".weight"])

        def heads(y):
            return y.reshape(1, len(tokens), h, d // h).transpose(1, 2)

        for i in range(layers):
            key = f"transformer.h.{i}."
            u = norm(x, key + "ln_1")
            q, k, v = project(u, key + "attn.c_attn").chunk(3, -1)
            if adapted and i >= layers - depth:
                left, right = adapter[i - layers + depth].unbind(1)
                q = q + (u @ left[0]) @ right[0].T
                v = v + (u @ left[1]) @ right[1].T
            attn = F.scaled_dot_product_attention(
                heads(q), heads(k), heads(v), is_causal=True
            )
            x = x + project(attn.transpose(1, 2).reshape(-1, d), key + "attn.c_proj")
            mid = project(norm(x, key + "ln_2"), key + "mlp.c_fc")
            x = x + project(F.gelu(mid, approximate="tanh"), key + "mlp.c_proj")
        logits = norm(x[-last:], "transformer.ln_f") @ embeddings.T
        check(bool(torch.isfinite(logits).all()))
        return logits

    def empty():
        return {
            "nll": 0.0,
            "correct": 0,
            "greedy_correct": 0,
            "exact": 0,
            "greedy_ns": 0,
        }

    scores = [empty(), empty()]
    repeat = wins = regressions = 0
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    for i, (prompt, target) in enumerate(req["pairs"]):
        hits = [False, False]
        repeat += int(target == [prompt[-1]] * len(target))
        # Alternate order to distribute warm cache effects.
        for arm in (i % 2, 1 - i % 2):
            s = scores[arm]
            logits = forward(prompt + target[:-1], arm, len(target))
            labels = torch.tensor(target)
            s["nll"] += F.cross_entropy(logits, labels, reduction="sum").item()
            s["correct"] += int((logits.argmax(-1) == labels).sum())
            # No teacher forcing. Length is externally fixed, no EOS inferred.
            context = prompt.copy()
            before = time.perf_counter_ns()
            for _ in target:
                context.append(int(forward(context, arm, 1).argmax()))
            s["greedy_ns"] += time.perf_counter_ns() - before
            actual = context[len(prompt) :]
            hits[arm] = actual == target
            s["exact"] += int(hits[arm])
            s["greedy_correct"] += sum(
                a == b for a, b in zip(actual, target, strict=True)
            )
        wins += int(hits[1] and not hits[0])
        regressions += int(hits[0] and not hits[1])
    check(all(math.isfinite(s["nll"]) for s in scores))
    return {
        "baseline": scores[0],
        "candidate": scores[1],
        "repeat_exact": repeat,
        "wins": wins,
        "regressions": regressions,
        "cpu_ns": time.process_time_ns() - cpu,
        "elapsed_ns": time.perf_counter_ns() - start,
        "peak_bytes": peak(),
        "samples": len(req["pairs"]),
        "tokens": sum(len(y) for _, y in req["pairs"]),
    }


if __name__ == "__main__":
    try:
        print(json.dumps(measure(json.load(sys.stdin)), allow_nan=False))
    except Exception:  # noqa: BLE001 - token data must never reach diagnostics
        sys.exit(1)
