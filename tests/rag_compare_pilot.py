"""Opt-in local hardware smoke. Synthetic files and questions only, no training or labels for promotion."""

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

from worker import atlas, local_order, memory
from worker import rag_compare as rc

from .semantic_pilot import CASES
from .test_memory import setup
from .test_system import fixture


async def registered_trial(e, sample):
    """Manual protocol smoke, no claim of independent real-world quality."""
    from .test_rag_reports import COMPARE, HISTORY, client, pair

    # Synthetic deterministic labels are derived from definitions in this
    # fixture. No holdout query is issued before registering the criteria.
    data = sample.model_dump() | {
        "confirmed": True,
        "archive": True,
        "owner_judgments": False,
        "provenance": {
            "origin": "user_provided",
            "judgment": "objective",
            "license": "synthetic-fixture",
            "source_sha256": rc.labels(sample),
            "rights_verified": True,
            "consent": True,
            "purpose": "evaluation",
        },
        "trial": {"action": "register", "independent": True},
    }
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")

        async def submit():
            response = await c.post(COMPARE, json=data)
            response.raise_for_status()
            return response.json()

        plan = (await submit())["trial"]
        if plan["status"] != "READY":
            raise RuntimeError("unavailable declaration")
        data["trial"].update(action="run", receipt=plan["receipt"])
        report = await submit()
        stored = (await c.get(HISTORY)).json()["report"]
        if (
            stored["trial"] != report["trial"]
            or stored["trial"]["receipt"] != plan["receipt"]
            or stored["trial"]["status"] != "RECORDED"
            or (await submit())["trial"]["archive_version"]
            != stored["archive"]["version"]
        ):
            raise RuntimeError("inconsistent receipt")
        return stored


async def pilot(context_budget=None, multi_source=False, registered=False):
    if not local_order.present():
        raise RuntimeError("local encoder unavailable")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            setup(e)
            e.daemon = True
            e.cfg.agent_rag = True
            for provider in e.providers.adapters:
                e.providers.save("provider/" + provider, enabled=False)
            if registered:
                from .test_file_view import commit

                symbols = (
                    "flow_meter_west",
                    "seal_probe_east",
                    "pressure_map_north",
                    "rotor_sensor_south",
                )
                for name in symbols:
                    (e.cwd / (name + ".py")).write_text(
                        "def " + name + "(): return 1\n"
                    )
                commit(e.cwd)
            await atlas.refresh(e, "demo")
            start = time.monotonic()
            count = await atlas.fill(e, "demo")
            indexing_ms = (time.monotonic() - start) * 1000
            if count <= 0:
                raise RuntimeError("encoder unavailable or busy")
            revision = memory.head(memory.scope(e, "demo", False)[2])
            sample = rc.Sample(
                revision=revision,
                epoch=atlas.epoch(e, "demo"),
                k=3,
                context_budget=context_budget,
                cases=[
                    rc.Question(query=query, relevance={path: 1})
                    for query, path in CASES
                ]
                + [
                    rc.Question(query=q, relevance={}, no_answer=True)
                    for q in (
                        "lunar orbit telemetry",
                        "экспорт аудио в mp3",
                        "vacuum pump calibration",
                        "перерасчёт налога",
                    )
                ],
            )
            if multi_source:
                sample.cases[:2] = [
                    rc.Question(
                        query="tire_pressure SQLite WAL",
                        relevance={"map.py": 1, "decisions.md": 1},
                    ),
                    rc.Question(
                        query="Тормозная система SQLite WAL",
                        relevance={"guide.md": 1, "decisions.md": 1},
                    ),
                ]
            if registered:
                sample.cases = [
                    rc.Question(query=name, relevance={name + ".py": 1})
                    for name in symbols
                ] + [
                    rc.Question(query=name, relevance={}, no_answer=True)
                    for name in ("crystal_mixer_zeta", "helical_chamber_octane")
                ]
                report = await registered_trial(e, sample)
            else:
                report = await rc.run(e, "demo", sample, lambda: None)
            print(
                json.dumps(
                    {
                        "origin": "synthetic-smoke-only",
                        "multi_source": multi_source,
                        "encoded": count,
                        "encoding_ms": indexing_ms,
                        **report,
                    }
                )
            )
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--local-npu", required=True, action="store_true")
    args.add_argument(
        "--context-budget", type=int, choices=range(128, rc.BUDGET + 1), metavar="BYTES"
    )
    args.add_argument("--multi-source", action="store_true")
    args.add_argument(
        "--registered",
        action="store_true",
        help="Disposable, prospective Atlas shadow run",
    )
    options = args.parse_args()
    if options.registered and (
        options.multi_source or options.context_budget == rc.BUDGET
    ):
        args.error("use the registered corpus and a smaller limit or no limit")
    asyncio.run(pilot(options.context_budget, options.multi_source, options.registered))
