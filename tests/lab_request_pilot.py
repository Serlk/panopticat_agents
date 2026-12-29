"""Private, disposable CPU request pilot. Never use live projects or real prompts."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from statistics import median

from worker import lab_registry as reg
from worker import lab_release as release

from .lab_inference_pilot import command, signed_fixture, stats
from .test_lab_pilots import CATEGORY, FUSION, holdout, train_reranker
from .test_lab_release import validated_classifier
from .test_system import fixture


def group(n=2):
    return {
        "benchmark": FUSION,
        "question": True,
        "semantic": True,
        "candidates": [
            {
                "lexical": 1,
                "cosine": 0.6 if i % 2 else 0.7,
                "suggestion": False,
                "extra": [5, 1 if i % 2 else -1],
            }
            for i in range(n)
        ],
    }


def classification():
    return {"benchmark": CATEGORY, "kind": "task", "extra": [1, -1]}


async def setup(engine, home, method):
    if method == "linear":
        job, *_ = await validated_classifier(engine)
    else:
        job = await train_reranker(engine)
        holdout(engine, 30)
        assert (
            release.evaluate(engine, "demo", job, "reference", 1)["status"] == "PASSED"
        )
    return await signed_fixture(engine, home, task=job)


def compare_series(home):
    groups = [group(4) for _ in range(8)]
    for i, query in enumerate(groups):
        query["question"] = bool(i % 2)
        query["candidates"][0]["extra"] = [5, i - 4]
    singles = [reg.encode(item) for item in groups]
    packed = reg.encode(groups)

    def call(payload):
        response = command(home, "request", payload, "rerank")
        response.check_returncode()
        return json.loads(response.stdout)

    samples = {"separate": [], "packed": []}
    differences = []
    for i in range(8):
        result = {}
        for name in ("separate", "packed") if i % 2 == 0 else ("packed", "separate"):
            before = time.perf_counter_ns()
            result[name] = (
                [call(x) for x in singles] if name == "separate" else call(packed)
            )
            samples[name].append((time.perf_counter_ns() - before) / 1e6)
        assert result["separate"] == result["packed"]
        differences.append(samples["separate"][-1] - samples["packed"][-1])
    return {
        "pairs": len(differences),
        "groups": len(groups),
        "candidates_per_group": 4,
        "separate_wall_ms": samples["separate"],
        "packed_wall_ms": samples["packed"],
        "separate_median_ms": median(samples["separate"]),
        "packed_median_ms": median(samples["packed"]),
        "delta_median_ms": median(differences),
        "min_delta_ms": min(differences),
    }


async def main():
    if os.environ.get("TEST_ISOLATION") != "1":
        raise SystemExit("Require TEST_ISOLATION=1")
    reports = {}
    for method in ("linear", "rerank"):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            engine = fixture(home)
            try:
                await setup(engine, home, method)
                for n in [1] if method == "linear" else [2, 32]:
                    raw = reg.encode(
                        classification() if method == "linear" else group(n)
                    )
                    launches = []
                    expected = None
                    for _ in range(20):
                        before = time.perf_counter_ns()
                        result = command(home, "request", raw, method)
                        launches.append((time.perf_counter_ns() - before) / 1e6)
                        result.check_returncode()
                        out = json.loads(result.stdout)
                        if method == "linear":
                            assert out["positive"] and not out["baseline"]
                        else:
                            assert out["order"] == list(range(1, n, 2)) + list(
                                range(0, n, 2)
                            )
                        assert expected is None or expected == result.stdout
                        expected = result.stdout
                    result = command(home, "record-request", raw, method)
                    result.check_returncode()
                    report = json.loads(result.stdout)
                    reports[f"{method}_{n}"] = {
                        "process_wall_ms": stats(launches) | {"p50": median(launches)},
                        "launches": len(launches),
                        "handler": {
                            k: v
                            for k, v in report.items()
                            if k
                            not in (
                                "model",
                                "digest",
                                "comparison",
                                "measurement_digest",
                            )
                        },
                    }
                if method == "rerank":
                    reports["series"] = compare_series(home)
            finally:
                await engine.close()
                engine.db.close()
    print(json.dumps(reports, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())
