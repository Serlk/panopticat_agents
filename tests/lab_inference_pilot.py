"""Measure signed local predictions with a disposable project, key and CPU model."""

import asyncio
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from worker import lab_diagnostics as diag
from worker import lab_registry as reg
from worker import lab_release as release
from worker.policy import ROOT

from .test_lab_diagnostics import fixture as diagnostic_fixture
from .test_lab_diagnostics import observation
from .test_system import fixture

TARGET = "diag_memory"


async def signed_fixture(engine, home, *, task=None):
    engine.register(engine.cwd, "demo")
    for provider in engine.providers.adapters:
        engine.providers.save("provider/" + provider, enabled=False)
    if task is None:
        task, _ = await diagnostic_fixture(engine, TARGET)
    ns = reg.scope(engine, "demo")
    key = Ed25519PrivateKey.generate()
    directory = home / ".config/kimi-worker/lab-reviewers"
    directory.mkdir(mode=0o700, parents=True)
    (directory / (ns + ".pub")).write_bytes(key.public_key().public_bytes_raw())
    config = (
        (ROOT / "config.example.toml")
        .read_text()
        .replace('"~/.local/state/kimi-worker"', json.dumps(str(engine.root)))
        .replace('"~/.local/share/kimi-worker-demo"', json.dumps(str(engine.cwd)))
    )
    (directory.parent / "config.toml").write_text(config)

    def model():
        return reg.fetch(engine, ns, "model", task, 1)

    def transition(action, **kw):
        release.transition(engine, "demo", task, action, model()["digest"], **kw)

    with patch.object(release, "PUBLIC", directory):
        transition("shadow")
        transition("approve", signature=key.sign(release.challenge(ns, model())))
        transition("activate", confirmed=True)
    return directory, model()


def command(home, action, payload, method=TARGET):
    return subprocess.run(
        [sys.executable, "-B", "-m", "worker.lab_release", "demo", action, method],
        cwd=ROOT,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", "TEST_ISOLATION": "1"},
        input=payload,
        capture_output=True,
        timeout=20,
        check=False,
    )


def stats(samples):
    ordered = sorted(samples)
    return {
        f"p{q}": round(ordered[math.ceil(q * len(samples) / 100) - 1], 6)
        for q in (50, 95)
    }


def measure(fn, n):
    fn()
    elapsed = []
    start_cpu = time.process_time_ns()
    for _ in range(n):
        t = time.perf_counter_ns()
        fn()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
    return {
        "runs": n,
        "cpu_ms_mean": round((time.process_time_ns() - start_cpu) / 1e6 / n, 6),
        **stats(elapsed),
    }


def benchmark(e, home, model):
    entries = [observation(TARGET, i) for i in range(32)]
    w = release.verify(e, "demo", model)
    x = diag.observe(reg.Benchmark.model_validate(entries[0]["benchmark"]), entries[0])

    def one(row):
        return release.predict(e, "demo", TARGET, row)

    data = {
        "arithmetic_fixture_only": True,
        "unit": "ms",
        "predict_single": measure(lambda: one(entries[0]), 40),
        "algorithm_stamp": measure(diag.stamp, 40),
        "verify": measure(lambda: release.verify(e, "demo", model), 40),
        "kernel": measure(lambda: release.lab_cpu.prob(w, x), 2000),
    }

    def cli(action, payload):
        start = time.perf_counter_ns()
        result = command(home, action, reg.encode(payload))
        elapsed = (time.perf_counter_ns() - start) / 1e6
        result.check_returncode()
        return json.loads(result.stdout), elapsed

    out, data["fresh_cli_single"] = cli("predict", entries[0])
    assert out == one(entries[0])
    for n in (1, 8, 32):
        rows = entries[:n]

        def singles(rows=rows):
            return [one(row) for row in rows]

        data[f"individual_{n}"] = measure(singles, 12)
        if hasattr(release, "predict_batch"):

            def batch(rows=rows):
                return release.predict_batch(e, "demo", TARGET, rows)

            assert batch() == singles()
            data[f"batch_{n}"] = measure(batch, 12)
            out, data[f"fresh_cli_batch_{n}"] = cli("predict-batch", rows)
            assert out == singles()
    if hasattr(release, "benchmark"):
        # Separate process so ru_maxrss does not include fixture preparation.
        report, data["fresh_cli_benchmark_ms"] = cli("benchmark", entries)
        assert report["digest"] == model["digest"] and report["repeatable"]
        data["owner_benchmark"] = {
            k: v for k, v in report.items() if k not in ("digest", "model")
        }
    if hasattr(release, "process_peak_rss"):
        data["fixture_peak_rss_bytes"] = release.process_peak_rss()
    else:
        data["legacy_ru_maxrss_kib"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
    return data


async def main():
    if os.environ.get("TEST_ISOLATION") != "1":
        raise SystemExit("Require TEST_ISOLATION=1")
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        e = fixture(home)
        try:
            directory, model = await signed_fixture(e, home)
            with patch.object(release, "PUBLIC", directory):
                print(json.dumps(benchmark(e, home, model), allow_nan=False))
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())
