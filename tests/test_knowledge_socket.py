import asyncio
import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

from worker import knowledge_socket as ks
from worker import memory

from .test_file_view import commit
from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


@host
@run
async def test_search_only_ipc(e):
    e.daemon = True
    e.register(e.cwd, "demo")
    path = e.cwd / "motor.gd"
    path.write_text("const MOTOR = 50\n")
    commit(e.cwd)
    path.write_text('"sokol": {\n "wheel_watts":130000.}')
    (e.cwd / "unsaved.md").write_text("neverCommitted")
    e.cfg.local_order = True
    addr = Path.home() / ".cache/codex-tmp" / f"ks-{os.getpid()}.sock"

    async def send(**data):
        reader, writer = await asyncio.open_unix_connection(addr)
        try:
            writer.write(json.dumps({"version": 1, **data}).encode() + b"\n")
            await writer.drain()
            return json.loads(await reader.readline())
        finally:
            writer.close()

    async with await ks.listen(e, addr, reload=False):
        assert stat.S_IMODE(addr.stat().st_mode) == 0o600
        assert (await send(list="dem"))["result"] == {"projects": ["demo"]}
        req = {
            "project": "demo",
            "query": "сколько лошадей у сокола",
            "working": False,
            "semantic": False,
        }
        assert not (await send(search=req))["result"]["hits"]
        req["working"] = True
        with (
            patch.object(memory.local_order, "present", return_value=True),
            patch.object(memory, "embed", fake),
        ):
            result = (await send(search={**req, "semantic": True}))["result"]
        assert result["hits"][0]["power"]["metric_hp"] == 176.8
        assert "excerpt" not in result["hits"][0]
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        assert not (await send(search={**req, "query": "neverCommitted"}))["result"][
            "hits"
        ]
        for invalid in [
            {"method": "desktop_session"},
            {"method": "kimi_apply"},
            {"list": "", "role": "control"},
            {"version": 2, "list": ""},
            {"search": {**req, "project": "../demo"}},
            {"search": {**req, "project": "other"}},
            {"search": {**req, "path": "motor.gd"}},
            {"search": {**req, "working": "true"}},
            {"search": {**req, "query": "token=alpha-fake-value"}},
        ]:
            assert (await send(**invalid)) == {"error": "unavailable"}
        assert not e.all()
        e.cfg.allowed_projects["demo"].exclude = ["motor.gd"]
        assert not (await send(search=req))["result"]["hits"]


@run
async def test_optional_connector_fails_closed(e):
    with patch.object(ks, "listen", side_effect=OSError):
        async with ks.optional(e):
            assert not e.all()


@host
@run
async def test_cancelled_scan_keeps_slot_until_exit(e):
    import threading

    import pytest

    started, stop = threading.Event(), threading.Event()

    def slow(*args):
        started.set()
        stop.wait(timeout=5)

    e.daemon = True
    e.register(e.cwd, "demo")
    req = memory.Search(query="test", semantic=False)
    with patch.object(memory, "repository", slow):
        task = asyncio.create_task(memory.search(e, "demo", req, launcher=True))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            await asyncio.sleep(0.01)
            with pytest.raises(ValueError, match="memory busy"):
                await memory.search(e, "demo", req, launcher=True)
        finally:
            stop.set()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not e.memory_busy


@host
@run
async def test_auto_project_questions(e):
    from .test_memory import vector

    e.daemon = True
    e.register(e.cwd, "demo")
    e.cfg.local_order = True
    (e.cwd / "motor.gd").write_text(
        '"cedar":{"name":"Дизель Кедра","wheel_watts":65000.,"peak_nm":245.}'
    )
    (e.cwd / "guide.md").write_text("# Running the service")
    commit(e.cwd)

    async def lookup(q):
        return await ks.answer(
            e,
            {
                "version": 1,
                "search": {
                    "project": "demo",
                    "query": q,
                    "semantic": False,
                    "auto": True,
                    "working": False,
                },
            },
        )

    question = "что с тягой у кедра"

    def semantic(inputs):
        assert len(inputs) <= 8
        return [
            vector(
                x["task"] == "query"
                or "крутящий" in x["text"]
                or "peak_nm" in x["text"]
            )
            for x in inputs
        ]

    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=semantic) as model,
    ):
        assert (await lookup("сколько сил в кедре"))["hits"][0]["power"][
            "metric_hp"
        ] == 88.4
        assert (await lookup("какой момент у кедра"))["hits"][0]["quantity"][
            "value"
        ] == 245
        await lookup("motor.gd")
        model.assert_not_awaited()
        hit = (await lookup(question))["hits"][0]
        assert hit["suggestion"]["value"] == 245 and hit["match"] == "both"
        assert not {"_facets", "quantity", "power"} & hit.keys()
        model.side_effect = lambda inputs: [vector() for _ in inputs]
        assert all("suggestion" not in hit for hit in (await lookup(question))["hits"])
        model.side_effect = lambda inputs: [
            vector(
                x["task"] == "query"
                or "крутящий" in x["text"]
                or "Running" in x["text"]
            )
            for x in inputs
        ]
        report = await lookup(question)
        assert all("suggestion" not in hit for hit in report["hits"])
        # A spurious similarity of 1.0 cannot displace the named entity.
        assert {hit["path"] for hit in report["hits"]} == {"motor.gd"}
        assert (await lookup("Как поднять сервис?"))["hits"][0]["path"] == "guide.md"
        model.side_effect = TimeoutError
        fallback = await lookup(question)
        assert fallback["mode"] == "OFFLINE" and fallback["hits"]
        assert not any("suggestion" in h for h in fallback["hits"])
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
