"""Reproduce the overhead of request attribution with a synthetic offline turn."""

import asyncio
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from worker import adapters, runtime

from .test_codex_request import MODEL, TOTAL, offline
from .test_system import fixture


def summary(samples):
    return {
        "median_ms": round(statistics.median(samples), 2),
        "p95_ms": round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1], 2),
    }


async def measure():
    if os.environ.get("TEST_ISOLATION") != "1" or not __debug__:
        raise SystemExit("use TEST_ISOLATION=1 with assertions enabled")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        disabled, enabled = [], []
        try:
            with patch.object(adapters, "codex_carrier", side_effect=offline):
                for i in range(12):
                    first = bool(i % 2)
                    for mode in (first, not first):
                        engine.cfg.codex_request_metrics = mode
                        start = time.perf_counter_ns()
                        _, report, _ = await runtime.invoke(
                            engine.cfg,
                            engine.root,
                            "synthetic",
                            None,
                            None,
                            provider="codex",
                        )
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        data = report["_usage"]
                        assert all(data[k] == v for k, v in TOTAL.items())
                        if mode:
                            assert data["request_evidence"].model == MODEL
                        else:
                            assert "request_evidence" not in data
                        if i >= 2:
                            (enabled if mode else disabled).append(elapsed)
        finally:
            await engine.close()
            engine.db.close()
        delta = [b - a for a, b in zip(disabled, enabled, strict=True)]
        return {
            "pairs": len(delta),
            "disabled": summary(disabled),
            "enabled": summary(enabled),
            "paired_median_delta_ms": round(statistics.median(delta), 2),
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(measure())))
