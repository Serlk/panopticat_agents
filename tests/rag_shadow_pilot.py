"""Opt-in local hardware smoke test. Never a training dataset or a quality claim."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from worker import lab_release, local_order, rag_compare, rag_shadow

from .test_rag_compare import init
from .test_rag_shadow import active, sample
from .test_system import fixture


async def pilot(registered=False):
    if os.environ.get("TEST_ISOLATION") != "1" or not local_order.present():
        raise SystemExit("Local NPU and test isolation required")
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        try:
            for provider in e.providers.adapters:
                e.providers.save("provider/" + provider, enabled=False)
            op = sample(await init(e))
            directory, _ = await active(e, op)
            # init() seeds fake Atlas vectors for tests. The shadow search uses
            # memory_vectors, initially empty here. Compute both sets on hardware.
            from worker import atlas

            e.db.execute("UPDATE rag_units SET vector=NULL WHERE project='demo'")
            count = await atlas.fill(e, "demo")
            if not count:
                raise RuntimeError("index not encoded")
            with patch.object(lab_release, "PUBLIC", directory):
                if registered:
                    from .rag_compare_pilot import registered_trial

                    op.cases.extend(
                        [
                            rag_compare.Question(
                                query="test_add", relevance={"test_app.py": 1}
                            ),
                            rag_compare.Question(
                                query="retry_delay", relevance={"timing.py": 1}
                            ),
                            rag_compare.Question(
                                query="timing", relevance={"timing.py": 1}
                            ),
                            rag_compare.Question(
                                query="missingopaqueidentifier",
                                no_answer=True,
                                relevance={},
                            ),
                        ]
                    )
                    report = await registered_trial(e, op)
                else:
                    async with rag_compare.exclusive(e):
                        report, _ = await rag_shadow.compare(
                            e, "demo", op, lambda: None
                        )
            print(
                json.dumps(
                    {
                        "purpose": "synthetic-hardware-smoke-only",
                        "encoded": count,
                        **(
                            {
                                "trial_status": report["trial"]["status"],
                                "checks": report["trial"]["checks"],
                                "verdict": report["trial"]["verdict"],
                                "baseline": report["baseline"]["scores"],
                                "candidate": report["candidate"]["scores"],
                                "false_hits": report["false_hits"],
                            }
                            if registered
                            else {}
                        ),
                        **{
                            k: report[k]
                            for k in (
                                "cases",
                                "search_ms",
                                "prediction_ms",
                                "prediction_thread_cpu_ms",
                                "overhead_ms",
                                "coverage",
                                "multiple_files",
                                "changed",
                                "total_ms",
                            )
                        },
                    }
                )
            )
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", required=True, action="store_true")
    parser.add_argument("--registered", action="store_true")
    asyncio.run(pilot(parser.parse_args().registered))
