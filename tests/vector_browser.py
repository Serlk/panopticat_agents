"""Browser integration using disposable sources and synthetic 256-D vectors."""

import asyncio
import math
import os
import random
import struct
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn

from worker import atlas, center, index_versions, local_order, memory, skill_review

from .test_file_view import commit
from .test_system import fixture


def embedding(x, y):
    vector = (x, y, 0.6, *([0.0] * 253))
    length = math.hypot(*vector)
    return struct.pack("<256f", *(a / length for a in vector))


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        engine.daemon = True
        engine.cfg.local_order = True
        engine.register(engine.cwd, "demo")
        from .test_profiles import put

        for name in ("fixture-alpha", "fixture-beta", "guide"):
            path = engine.root / "profile-skills/projects/demo/shared" / name
            path.mkdir(parents=True)
            (path / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: fixture skills\n---\nPrivate instructions."
            )
        put(
            engine,
            text='[skills]\nshared=["fixture-alpha","fixture-beta","guide"]\n[skill_policy.requires]\nfixture-alpha=["guide"]\n[skill_policy.conflicts]\nfixture-alpha=["fixture-beta"]',
        )

        folder = Path(tmp) / "standalone"
        folder.mkdir()
        (folder / "readme.md").write_text(
            "# Hydraulic circuit\nIndependentCylinderGuide"
        )
        (folder / ".engineering").mkdir()
        (folder / ".engineering" / "notes.md").write_text(
            "# Hydraulic circuit\nIndependentProjectNotes"
        )
        folder_id = engine.register(folder, watch=True)
        for provider in engine.providers.adapters:
            engine.providers.save("provider/" + provider, enabled=False)
        for group in ("queue", "events", "storage", "retry", "tests"):
            (engine.cwd / (group + ".py")).write_text(
                "".join(f"def {group}_{i}():\n    return {i}\n" for i in range(18))
            )
        (engine.cwd / "guide.md").write_text(
            "".join(f"# Event {i}\nSample text\n" for i in range(14))
        )
        (engine.cwd / "architecture.md").write_text(
            "".join(f"# Design {i}\nSample text\n" for i in range(8))
        )
        commit(engine.cwd)
        await atlas.refresh(engine, "demo")
        rng = random.Random(741)
        for idx, path in list(engine.db.execute("SELECT rowid,path FROM rag_units")):
            x, y = {
                "queue.py": (0.2, 0.6),
                "events.py": (0.7, 0.1),
                "tests.py": (-0.6, 0.04),
                "guide.md": (-0.3, -0.6),
                "architecture.md": (-0.15, -0.4),
            }.get(path, (0.1, -0.15))
            engine.db.execute(
                "UPDATE rag_units SET vector=? WHERE rowid=?",
                (embedding(rng.gauss(x, 0.18), rng.gauss(y, 0.17)), idx),
            )

        proposal = (
            os.environ.get("TEST_ISOLATION") == "1"
            and os.environ.get("TEST_INDEX_PLAN") == "1"
        )
        if proposal:
            engine.db.execute(
                "UPDATE rag_units SET vector=NULL WHERE path IN ('storage.py','retry.py')"
            )
        signed = (
            os.environ.get("TEST_ISOLATION") == "1"
            and os.environ.get("TEST_RERANK") == "1"
        )
        reviewer = nullcontext()
        if signed:
            from worker import lab_release

            from .test_rag_shadow import active

            op = SimpleNamespace(
                revision=memory.head(memory.scope(engine, "demo", False)[2])
            )
            directory, _ = await active(engine, op)
            reviewer = patch.object(lab_release, "PUBLIC", directory)

        async def fake(rows):
            if (
                rows[0]["task"] == "document"
                or rows[0]["text"] == "fixture-alpha"
                or len(rows) in (2, 3, 12)
                or (
                    signed
                    and rows[0]["text"]
                    in (
                        "storage",
                        "retry",
                        "missinggalaxy",
                        "events_2",
                        "queue_6",
                        "retry_3",
                        "storage_1",
                        "tests_4",
                        "missingrankcontrol",
                    )
                )
            ):
                return [
                    embedding(1, 0)
                    if "storage" in r["text"]
                    else embedding(-1, 0)
                    if "retry" in r["text"]
                    else embedding(0, 1)
                    for r in rows
                ]
            assert rows == [{"task": "query", "text": "повторная обработка событий"}]
            return [embedding(0.68, 0.1)]

        from .test_skill_review import authority, sign

        pub, key = authority(engine)
        with (
            patch.object(skill_review, "PUBLIC", pub.parent),
            reviewer,
            patch("worker.cloud.home", return_value=Path(tmp)),
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", fake),
        ):
            app = center.app_for(engine, ui / "dist")
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            runner = asyncio.create_task(server.serve())
            proc = None
            try:
                while not server.started and not runner.done():
                    await asyncio.sleep(0.05)
                port = server.servers[0].sockets[0].getsockname()[1]
                center.HOST = f"127.0.0.1:{port}"
                center.ORIGIN = "http://" + center.HOST
                proc = await asyncio.create_subprocess_exec(
                    "node",
                    "check-proposals.mjs" if proposal else "check-vectors.mjs",
                    str(port),
                    cwd=ui,
                    stdout=asyncio.subprocess.PIPE,
                    stdin=asyncio.subprocess.PIPE,
                    env=os.environ | {"TEST_SKILL_HANDOFF": "1"},
                )
                code = (
                    (await asyncio.wait_for(proc.stdout.readline(), 40))
                    .decode()
                    .strip()
                )
                assert code
                engine.pair({"code": code, "role": "control"})
                if not proposal:
                    async with asyncio.timeout(45):
                        while line := await proc.stdout.readline():
                            if line.strip() == b"skill-review-ready":
                                break
                        assert line
                        (receipt,) = [
                            r[0]
                            for r in engine.db.execute(
                                "SELECT digest FROM lab_objects WHERE kind='skill_trial' ORDER BY json_extract(body,'$.created') DESC LIMIT 1"
                            )
                        ]
                        raw = skill_review.handoff(
                            engine, "demo", receipt, "traction friction"
                        )
                        skill_review.handoff(
                            engine,
                            "demo",
                            receipt,
                            "traction friction",
                            signed=sign(key, raw),
                        )
                        from worker import lab_registry, skill_release

                        skill_release.activate(
                            engine, "demo", raw, lab_registry.sha(raw)
                        )
                        proc.stdin.write(b"recorded")
                        await proc.stdin.drain()
                # Allow the UI to request a real rebuild. Drive the regular
                # indexer against the controlled encoder without waiting for AC idle.
                async with asyncio.timeout(60):
                    while proc.returncode is None:
                        job = index_versions.trial(engine.db, "demo")
                        if job and job["state"] == "BUILDING":
                            await atlas.fill(engine, "demo")
                        else:
                            await asyncio.sleep(0.05)
                    await proc.communicate()
                assert index_versions.trial(engine.db, "demo")["state"] == "ROLLED_BACK"
                assert proc.returncode == 0
                assert not engine.db.execute(
                    "SELECT 1 FROM folder_grants WHERE project=?", (folder_id,)
                ).fetchone()
                print(
                    "Predeclared vector trial and rollback history passed."
                    if proposal
                    else "Projection, real UI index rebuild, evaluation, activation, rollback and comparison on fixture passed."
                )
            finally:
                if proc and proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                server.should_exit = True
                await runner
                await engine.close()
                engine.db.close()


if __name__ == "__main__":
    asyncio.run(main())
