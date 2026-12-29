"""One isolated supervised, distillation or DPO GPT-2 epoch with low-rank Q/V deltas. No model code."""

import base64
import hashlib
import json
import math
import random
import resource
import struct
import sys
import time

sys.path.insert(0, "/runtime")
import safetensors
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint


def check(ok):
    if not ok:
        raise ValueError("invalid input")


def pack(vector):
    return base64.b64encode(
        struct.pack(f"<{vector.numel()}f", *vector.detach().tolist())
    ).decode()


def unpack(buf, n):
    t = torch.tensor(struct.unpack(f"<{n}f", base64.b64decode(buf, validate=True)))
    check(bool(torch.isfinite(t).all()))
    return t


def step(req):
    start = time.monotonic()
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
        check(hashlib.file_digest(f, "sha256").hexdigest() == req["base_sha256"])
    weights = load_file("/base.safetensors", device="cpu")
    check(
        all(
            w.dtype == torch.float32
            and not w.requires_grad
            and bool(torch.isfinite(w).all())
            for w in weights.values()
        )
    )
    arch = req["arch"]
    d, h, layers = arch["hidden"], arch["heads"], arch["layers"]
    cfg = req["adapter"]
    check(req["method"] in {"lora", "dpo", "distillation"})
    opt = cfg.get("distillation")
    check((req["method"] == "distillation") == bool(opt))
    dense = opt and opt["targets"] == "offline_logits"
    if dense:
        temperature = opt["temperature"]
        check(0.25 <= temperature <= 10)
    preference = req["method"] == "dpo"
    beta = cfg.get("beta")
    check((beta is not None) == preference)
    if preference:
        check(0.01 <= beta <= 1)
    check(
        all(
            len(row) == (5 if preference or (dense and row[0] == "train") else 4)
            for row in req["rows"]
        )
    )
    rank, depth = cfg["rank"], cfg["last_layers"]
    n = 4 * d * rank * depth
    torch.manual_seed(req["seed"])
    params = torch.zeros(depth, 2, 2, d, rank)
    params[:, :, 0].normal_(std=1 / math.sqrt(d))
    prev = req["previous"]
    v = unpack(prev["weights"], n) if prev else params.flatten()
    v.requires_grad_(True)
    base = torch.zeros_like(v)

    def forward(ids, vector, training):
        matrices = vector.view(depth, 2, 2, d, rank)

        def norm(y, key):
            return F.layer_norm(
                y, (d,), weights[key + ".weight"], weights[key + ".bias"], 1e-5
            )

        def block(x, i):
            prefix = f"transformer.h.{i}."

            def fc(t, name):
                return (
                    t @ weights[prefix + name + ".weight"]
                    + weights[prefix + name + ".bias"]
                )

            u = norm(x, prefix + "ln_1")
            q, k, value = fc(u, "attn.c_attn").chunk(3, -1)
            if i >= layers - depth:
                a, b = matrices[i - layers + depth].unbind(1)
                # alpha=rank, so the scale is exactly one.
                q = q + (u @ a[0]) @ b[0].T
                value = value + (u @ a[1]) @ b[1].T

            def heads(t):
                return t.view(1, -1, h, d // h).transpose(1, 2)

            result = F.scaled_dot_product_attention(
                heads(q), heads(k), heads(value), is_causal=True
            )
            x = x + fc(result.transpose(1, 2).reshape(-1, d), "attn.c_proj")
            mid = fc(norm(x, prefix + "ln_2"), "mlp.c_fc")
            return x + fc(F.gelu(mid, approximate="tanh"), "mlp.c_proj")

        embed = weights["transformer.wte.weight"]
        x = embed[ids] + weights["transformer.wpe.weight"][: len(ids)]
        for i in range(layers):
            if training and cfg["checkpointing"] and i >= layers - depth:
                x = checkpoint(
                    block, x, i, use_reentrant=False, preserve_rng_state=False
                )
            else:
                x = block(x, i)
        return norm(x, "transformer.ln_f") @ embed.T

    def loss(prompt, target, vector, training=False):
        ids = torch.tensor(prompt + target)
        logits = forward(ids[:-1], vector, training)[len(prompt) - 1 :]
        labels = ids[len(prompt) :]
        return F.cross_entropy(logits, labels, reduction="sum"), logits, labels

    def distillation_loss(row, vector, training=False):
        # Only the teacher-conditioned continuation positions have soft targets.
        prompt, target = row[2:4]
        ids = torch.tensor(prompt + target)
        logits = forward(ids[:-1], vector, training)[len(prompt) - 1 :]
        raw = base64.b64decode(row[4], validate=True)
        check(len(raw) == 4 * logits.numel() and sys.byteorder == "little")
        teacher = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape_as(
            logits
        )
        check(bool(torch.isfinite(teacher).all()))
        # Float64 avoids spurious negative KL near identical distributions.
        p = F.log_softmax(logits.double() / temperature, dim=-1)
        q = F.log_softmax(teacher.double() / temperature, dim=-1)
        divergence = F.kl_div(p, q, reduction="sum", log_target=True)
        check(divergence.item() >= -1e-8)
        return divergence.clamp_min(0) * temperature**2

    @torch.no_grad()
    def margin(row, vector):
        # log P(chosen|prompt) - log P(rejected|prompt), without length scaling.
        chosen = loss(row[2], row[3], vector)[0].item()
        rejected = loss(row[2], row[4], vector)[0].item()
        check(math.isfinite(chosen) and math.isfinite(rejected))
        return rejected - chosen

    references = {}

    def reference(row):
        # Rows stay alive for the epoch. Cache scalars only, never logits or graphs.
        key = id(row)
        if key not in references:
            references[key] = margin(row, base)
        return references[key]

    def dpo_backward(row, batch_size):
        # Recompute the two branches serially to keep only one autograd graph live.
        # The frozen model has no dropout and v is updated only after the batch.
        delta = margin(row, v) - reference(row)
        scale = (
            beta
            * torch.sigmoid(torch.tensor(-beta * delta, dtype=torch.float64)).item()
            / batch_size
        )
        (loss(row[2], row[3], v, True)[0] * scale).backward()
        (loss(row[2], row[4], v, True)[0] * -scale).backward()

    def preference_score(split, vector):
        count = correct = ties = wins = relative_ties = 0
        total = 0.0
        for row in req["rows"]:
            if row[0] != split:
                continue
            original = reference(row)
            current = original if vector is base else margin(row, vector)
            delta = current - original
            x = -beta * delta
            total += max(x, 0) + math.log1p(math.exp(-abs(x)))
            count += 1
            correct += current > 0
            ties += current == 0
            wins += delta > 0
            relative_ties += delta == 0
        return {
            "loss": total / count,
            "pair_accuracy": correct / count,
            "pair_ties": ties / count,
            "relative_wins": wins / count,
            "relative_ties": relative_ties / count,
        }

    @torch.no_grad()
    def score(split, vector):
        if preference:
            return preference_score(split, vector)
        total = count = correct = exact = sequences = 0
        for row in req["rows"]:
            if row[0] != split:
                continue
            if dense and split == "train":
                total += distillation_loss(row, vector).item()
                count += len(row[3])
                continue
            ce, logits, labels = loss(row[2], row[3], vector)
            matches = logits.argmax(-1) == labels
            total += ce.item()
            correct += matches.sum().item()
            count += len(labels)
            exact += int(matches.all())
            sequences += 1
        if dense and split == "train":
            return {"loss": total / count}
        return {
            "loss": total / count,
            "token_accuracy": correct / count,
            "teacher_forced_exact": exact / sequences,
        }

    epoch = req["epoch"]
    train = [r for r in req["rows"] if r[0] == "train"]
    random.Random(req["seed"] + epoch).shuffle(train)
    rate = cfg["learning_rate"] / math.sqrt(epoch)
    batch = cfg["accumulation"]
    count = steps = 0
    before = time.monotonic()
    for pos in range(0, len(train), batch):
        chunk = train[pos : pos + batch]
        tokens = sum(len(row[3]) + (len(row[4]) if preference else 0) for row in chunk)
        for row in chunk:
            if preference:
                dpo_backward(row, len(chunk))
            elif dense:
                (distillation_loss(row, v, True) / tokens).backward()
            else:
                (loss(row[2], row[3], v, True)[0] / tokens).backward()
        with torch.no_grad():
            torch.nn.utils.clip_grad_norm_([v], 1.0, error_if_nonfinite=True)
            v.add_(v.grad, alpha=-rate)
            v.grad = None
            check(bool(torch.isfinite(v).all()))
        count += tokens
        steps += 1
    elapsed = time.monotonic() - before
    validation = score("validation", v)["loss"]
    improved = not prev or validation < prev["best_loss"] - 1e-8
    best = v.detach() if improved else unpack(prev["best"], n)
    stale = 0 if improved else prev["stale"] + 1
    final = epoch == req["epochs"] or stale >= 4
    metrics = {}
    if final:
        metrics = score("test", best)
        metrics.update({"baseline_" + k: z for k, z in score("test", base).items()})
    train_loss = score("train", v)["loss"]
    return {
        "weights": pack(v),
        "best": pack(best),
        "stale": stale,
        "best_loss": validation if improved else prev["best_loss"],
        "metrics": metrics,
        "final": final,
        "history": {
            "epoch": epoch,
            "loss": train_loss,
            "validation_loss": validation,
            "learning_rate": rate,
            "steps": steps,
            "target_tokens": count,
            "tokens_per_second": count / elapsed,
            "samples_per_second": len(train) / elapsed,
            "seconds": time.monotonic() - start,
            "ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        },
    }


if __name__ == "__main__":
    try:
        print(json.dumps(step(json.load(sys.stdin)), allow_nan=False))
    except MemoryError:
        sys.exit(71)
    except Exception:  # noqa: BLE001 - prevent diagnostics from including input
        sys.exit(65)
