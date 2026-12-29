"""Opt-in synthetic evaluation only. No chat data, agent execution or policy writes outside the fixture."""

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from worker import context, embedding_profiles, profiles, semantic
from worker.policy import require

from .registered_pilot import device_guard
from .test_static_read import setup
from .test_system import fixture

DESCRIPTIONS = {
    "verify": "Report a reproducible check and cite evidence.",
    "geometry": "Check triangle mesh geometry, vertex order and surface normals.",
    "physics": "Inspect rigid body collisions, gravity and friction.",
    "client-only": "Review keyboard shortcuts and accessibility in the editor.",
}
# Targets are declared before retrieval. None means only the mandatory rule.
CASES = (
    ("Verify triangle mesh normals and vertex order", "geometry"),
    ("Проверь ориентацию граней полигональной сетки", "geometry"),
    ("Inspect rigid body collisions and friction", "physics"),
    ("Почему предметы проскальзывают при столкновении?", "physics"),
    ("Check keyboard shortcuts for accessibility", "client-only"),
    ("Проверь управление с клавиатуры в редакторе", "client-only"),
    ("Check sorting by timestamp", None),
    ("Сравни две даты", None),
)


def metrics(samples):
    predicted = sum(len(r["picked"]) for r in samples)
    relevant = sum(len(r["wanted"]) for r in samples)
    correct = sum(len(r["picked"] & r["wanted"]) for r in samples)
    return {
        "cases": len(samples),
        "mandatory_hits": sum("verify" in r["picked"] for r in samples),
        "relevant": relevant,
        "proposed": predicted,
        "irrelevant": predicted - correct,
        "precision": correct / predicted if predicted else None,
        "recall": correct / relevant,
        "exact_sets": sum(r["picked"] == r["wanted"] for r in samples),
        "instruction_bytes": sum(r["bytes"] for r in samples),
        "median_ms": round(statistics.median(r["ms"] for r in samples), 3),
        "max_ms": round(max(r["ms"] for r in samples), 3),
    }


def preflight(e):
    device_guard(e)
    # This pilot was sized for this service configuration. Refuse other
    # limits and active workloads without sending a probe to the encoder.
    for unit, expected in (
        ("socket", {"ActiveState": "active"}),
        (
            "service",
            {
                "ActiveState": "inactive",
                "StartLimitIntervalUSec": "10s",
                "StartLimitBurst": "5",
            },
        ),
    ):
        result = subprocess.run(
            [
                "/usr/bin/systemctl",
                "show",
                f"panopticat-npu.{unit}",
                "--property=" + ",".join(expected),
            ],
            capture_output=True,
            timeout=5,
            text=True,
            check=True,
        )
        require(
            dict(line.split("=", 1) for line in result.stdout.splitlines()) == expected,
            "unexpected device limits or state",
        )


async def pilot(e, npu):
    paths = setup(e)
    for name, description in DESCRIPTIONS.items():
        path = paths[name]
        path.write_text(path.read_text().replace("read fixture", description))
    _, p = profiles.stored(e, "demo")
    index = context.catalog(e, p)
    report = {
        "fixture": "skill-selection-v1",
        "top_k": 1,
        "activated": 0,
        "catalog": embedding_profiles.digest(
            {k: x.digest for k, x in index.entries.items() if x.scope != "kimi"}
        ),
    }
    for mode in ["POLICY", "TEXT", "NPU"] if npu else ["POLICY", "TEXT"]:
        samples = []
        e.cfg.local_order = mode == "NPU"
        if e.cfg.local_order:
            preflight(e)
        for query, wanted in CASES:
            if mode == "NPU" and samples:
                # Outside the lease and timer. Never replay a refused dispatch.
                await asyncio.sleep(4)
            start = time.perf_counter_ns()
            if mode == "POLICY":
                b = context.catalog(e, p).bundle(
                    "testing", p.routing["testing"].required_skills, "codex"
                )
                picked, size = set(b.hashes), b.size
            else:
                result = await semantic.inspect(
                    e,
                    "demo",
                    semantic.Inspect(
                        action="skills",
                        agent="codex",
                        category="testing",
                        query=query,
                        limit=1,
                    ),
                )
                require(
                    result["mode"] == mode,
                    f"expected {mode}, received {result['mode']}, experiment stopped",
                )
                require(
                    result["advisory_only"]
                    and not result["missing_required"]
                    and not result["skill_selection"]["blocked"],
                    "invalid policy",
                )
                picked = set(result["policy_selected"])
                for hint in result["recommendations"]:
                    picked.update([hint["name"], *hint["dependencies"]])
                size = result["skill_selection"]["proposed_bytes"]
            elapsed = (time.perf_counter_ns() - start) / 1e6
            require(
                "verify" in picked
                and picked <= DESCRIPTIONS.keys()
                and size == sum(index.entries[k].size for k in picked)
                and not e.all(),
                "unexpected selection or dispatch",
            )
            samples.append(
                {
                    "picked": picked,
                    "wanted": {"verify", wanted} if wanted else {"verify"},
                    "bytes": size,
                    "ms": elapsed,
                }
            )
        report[mode] = metrics(samples)
    if npu:
        report["space"] = embedding_profiles.SPACE
    return report


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--npu",
        action="store_true",
        help="Require live local embedding responses. Stop on fallback.",
    )
    args = parser.parse_args()
    require(os.getenv("TEST_ISOLATION") == "1", "requires test isolation")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            async with asyncio.timeout(90):
                print(json.dumps(await pilot(e, args.npu), indent=2))
        finally:
            e.db.close()


if __name__ == "__main__":
    asyncio.run(main())
