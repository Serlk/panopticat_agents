import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import uvicorn
from worker import center, local_order, memory, skill_duplicates

from tests.test_memory import vector
from tests.test_profiles import add, put
from tests.test_rag_advisor import prepare
from tests.test_system import fixture


async def main():
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        e = fixture(work)
        e.daemon = True
        add(e, "other")
        for pid, suffix, text in [
            ("demo", "alpha", "изолированная проверка альфа"),
            ("other", "beta", "проверка бета"),
        ]:
            name = f"fixture-{suffix}-skill"
            skill = e.root / "profile-skills" / "projects" / pid / "shared" / name
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {text}\n---\nfixture-only-instruction <img src=x onerror=alert(1)>\n"
            )
            cfg = e.cfg.allowed_projects[pid]
            cfg.providers = ["codex", "kimi"]
            extra = ""
            if pid == "demo":
                other = skill.parent / "fixture-gamma-skill"
                other.mkdir(mode=0o700)
                path = other / "SKILL.md"
                path.write_text(
                    "---\nname: fixture-gamma-skill\ndescription: третья задача\n---\nfixture\n"
                )
                path.chmod(0o600)
                extra = ',"fixture-gamma-skill"'
            put(
                e,
                pid,
                text=f'[skills]\nshared=["{name}"{extra}]\n[routing.testing]\nrequired_skills=["{name}"]\n',
            )

        async def offline(inputs):
            return [vector(row["text"] != "третья задача") for row in inputs]

        e.cfg.local_order = True
        e.cfg.agent_rag = True
        e.cfg.codex_supervision = False
        skill_duplicates.set_mode(e, "LOCAL", 0)
        with (
            patch.object(local_order, "present", return_value=True),
            patch.object(memory, "embed", side_effect=offline),
        ):
            await skill_duplicates.cycle(e)
        assert not e.all() and e.skill_prefilter.summary()["passed"] == 1
        for n in range(8):
            folder = work / f"watch-{n}"
            folder.mkdir()
            e.register(folder, watch=True)
        sibling = Path(__file__).resolve().parents[2]
        ui = sibling / (
            "ui" if (sibling / "ui/check-skills.mjs").is_file() else "panopticat"
        )
        assert (ui / "dist/index.html").is_file()
        server = uvicorn.Server(
            uvicorn.Config(
                center.app_for(e, ui / "dist"),
                host="127.0.0.1",
                port=0,
                log_level="error",
                access_log=False,
            )
        )
        serve = asyncio.create_task(server.serve())
        child = None
        try:
            while not server.started:
                if serve.done():
                    await serve
                await asyncio.sleep(0.035)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = f"http://{center.HOST}"
            child = await asyncio.create_subprocess_exec(
                "node",
                "check-skills.mjs",
                cwd=ui,
                stdout=asyncio.subprocess.PIPE,
                env=dict(os.environ, SKILL_UI_PORT=str(port)),
            )
            auth = (
                (await asyncio.wait_for(child.stdout.readline(), 15)).decode().strip()
            )
            e.pair({"code": auth, "role": "control"})

            # A second, fully offline sweep after the browser has explicitly
            # switched the disposable catalog into review mode.
            async def expect(marker):
                line = await asyncio.wait_for(child.stdout.readline(), 40)
                assert line.strip() == marker, line

            await expect(b"fixture-scan")
            assert skill_duplicates.status(e)["mode"] == "CODEX"
            complete = asyncio.Event()

            async def delayed(*args):
                await asyncio.wait_for(complete.wait(), 20)
                return (
                    None,
                    {"verdict": "KEEP_SEPARATE", "reason": "DIFFERENT_CONSTRAINTS"},
                    0,
                )

            codex, kimi = prepare(e, delayed)
            e.providers.save(skill_duplicates.STATE, next_at=0)
            with (
                patch.object(local_order, "present", return_value=True),
                patch.object(memory, "embed", side_effect=offline),
            ):
                await skill_duplicates.cycle(e)
            try:
                await expect(b"fixture-finish")
            finally:
                complete.set()
                await asyncio.gather(*e.live.values())
            assert len(codex.calls) == 1 and not kimi.calls
            output = await asyncio.wait_for(child.communicate(), 65)
            print(output[0].decode().strip())
            assert child.returncode == 0
        finally:
            if child and child.returncode is None:
                child.terminate()
                await child.wait()
            server.should_exit = True
            await serve
            e.db.close()


if __name__ == "__main__":
    if os.environ.get("TEST_ISOLATION") != "1":
        raise RuntimeError("Run only in test isolation")
    asyncio.run(main())
