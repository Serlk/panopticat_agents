"""Reproduce the numeric contract checks. Not a real-world quality benchmark."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

from worker import lab_jobs

from .test_lab_diagnostics import fixture as diagnostic_fixture
from .test_system import fixture


async def main():
    if os.environ.get("TEST_ISOLATION") != "1":
        raise SystemExit("Require TEST_ISOLATION=1")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        try:
            engine.register(engine.cwd, "demo")
            for provider in engine.providers.adapters:
                engine.providers.save("provider/" + provider, enabled=False)
            start = time.perf_counter()
            task, report = await diagnostic_fixture(engine, serve=False)
            duration = time.perf_counter() - start
            history = lab_jobs.get(engine, task)["history"]
            print(
                json.dumps(
                    {
                        "arithmetic_fixture_only": True,
                        "epochs": len(history),
                        "job_and_evaluation_seconds": duration,
                        "worker_peak_rss_mib": max(row["ram_mb"] for row in history),
                        "epoch_compute_ms": sum(row["seconds"] for row in history)
                        * 1000,
                        **{
                            k: report[k]
                            for k in (
                                "elapsed_ms",
                                "samples",
                                "baseline",
                                "candidate",
                                "status",
                            )
                        },
                    },
                    allow_nan=False,
                )
            )
        finally:
            await engine.close()
            engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())
