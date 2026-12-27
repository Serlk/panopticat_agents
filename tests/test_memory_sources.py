"""Offline-only checks with fake documents and a mock inference transport."""

import asyncio
import hashlib
import json
from unittest.mock import patch

import pytest
from worker import knowledge_socket as ks
from worker import memory, rag
from worker import memory_sources as sources
from worker import strata_mode as sm

from .test_file_view import commit
from .test_memory import fake
from .test_rag import Responder
from .test_strata_mode import make
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

ASK = "Какой двигатель используют обе дрезины?"
TABLE = """# Дрезины
| Шасси | Тяга | Сухая масса |
| --- | --- | --- |
| А | Бензиновый агрегат от макета | 44 |
| Б | Без тяги | 89 |
| В | Моторная тележка на оси | 38 |
"""


def prepare(e, content=TABLE):
    e.daemon = True
    e.register(e.cwd, "demo")
    (e.cwd / "trains.md").write_text("У обоих локомотивов двигатель Дизель-77")
    commit(e.cwd)
    path = e.cwd / "new.md"
    path.write_text(content)
    folder = e.root / "local-memory"
    folder.mkdir(mode=0o700)
    st = e.cwd.stat()
    manifest = folder / "demo.json"
    manifest.write_text(
        json.dumps(
            {
                "project": "demo",
                "version": 1,
                "root": [st.st_dev, st.st_ino],
                "files": {"new.md": hashlib.sha256(path.read_bytes()).hexdigest()},
            }
        )
    )
    manifest.chmod(0o600)
    return path, manifest


async def ask(e, **kwargs):
    return await ks.answer(
        e,
        {
            "version": 1,
            "search": {
                "project": "demo",
                "working": False,
                "semantic": False,
                "query": ASK,
                "auto_answer": True,
            }
            | kwargs,
        },
    )


@host
@run
async def test_two_variants_in_untracked_table_are_offline_only(e):
    prepare(e)
    e.cfg.local_order = True
    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", fake),
        patch.object(rag, "generate", side_effect=AssertionError),
    ):
        report = await ask(e)
        assert report["mode"] == "NPU" and report["local_source"]
        assert report["route"] == {"strata": "SKIPPED", "result": "EXTRACT"}
        assert [x["line"] for x in report["answer"]["citations"]] == [4, 6]
        assert "Дизель" not in report["answer"]["text"]
        assert all(x["path"] == "new.md" for x in report["hits"])
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        assert not e.db.execute("SELECT 1 FROM memory_scans").fetchone()
        events = e.db.execute(
            "select project_id,sanitized_payload from events where event_type='MEMORY_SEARCH'"
        ).fetchall()
        assert len(events) == 1 and events[0][0] is None
        assert set(json.loads(events[0][1])) == {
            "surface",
            "mode",
            "strata",
            "result",
            "matches",
            "duration_ms",
        }
        assert not (await ask(e, auto_answer=False))["local_source"]
        with pytest.raises(ValueError):
            await memory.search(
                e, "demo", memory.Search(query=ASK, auto_answer=True), client=True
            )
        with pytest.raises(ValueError):
            await ask(e, working=True)
        assert not (
            await ask(e, query="Какая погода в другом городе?", auto_answer=False)
        )["local_source"]


@host
@run
async def test_one_row_cannot_answer_for_both(e):
    prepare(e, TABLE.rsplit("| В", 1)[0])
    result = await ask(e)
    assert result["answer"] == {"status": "INSUFFICIENT"}


@host
@run
async def test_pinned_binding_changes_and_hidden_files(e):
    path, manifest = prepare(e)
    body = json.loads(manifest.read_text())
    manifest.chmod(0o644)
    assert (await ask(e))["local_stale"]
    manifest.chmod(0o600)
    for changes in (
        {"project": "other"},
        {"root": [0, 0]},
        {"files": {"../new.md": "f" * 64}},
        {"version": 2},
    ):
        manifest.write_text(json.dumps(body | changes))
        r = await ask(e)
        assert r["local_stale"] and not r["local_source"]
    manifest.write_text(json.dumps(body))
    path.write_text("changed")
    assert (await ask(e))["local_stale"]
    path.unlink()
    path.symlink_to(e.cwd / "trains.md")
    assert (await ask(e))["local_stale"]
    path.unlink()
    path.write_text(TABLE)
    (e.cwd / "alias.md").hardlink_to(path)
    assert (await ask(e))["local_stale"]


@host
@run
async def test_draft_change_during_inference(e):
    path, _ = prepare(e)
    e.cfg.local_order = True

    async def delayed(batch):
        path.write_text("private change")
        return await fake(batch)

    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", delayed),
        pytest.raises(ValueError, match="changed local source"),
    ):
        await ask(e)


@pytest.mark.parametrize(
    "filename,content",
    [
        ("a.json", '{"name":"Mars","engine":"E4"}'),
        ("a.yaml", "name: Mars\nengine: E4"),
        ("a.toml", 'name="Mars"\nengine="E4"'),
        ("a.csv", "name,engine\nMars,E4"),
        ("a.tsv", "name\tengine\nMars\tE4"),
    ],
)
def test_structured_sources(filename, content):
    hits = memory.describe(filename, content.encode(), "rev", "Mars")
    assert hits and "Mars" in hits[0]["text"]
    assert not memory.describe(
        filename, content.encode(), "rev", "Mars", excerpts=False
    )


@pytest.mark.parametrize(
    "filename,content",
    [
        ("a.json", '{"name":"Mars","name":"wrong"}'),
        ("a.json", '{"name":'),
        ("a.json", '{"password":"invented"}'),
        ("a.json", '{"pa\\u0073sword":"invented"}'),
        ("a.yaml", "x: &x [*x]"),
        ("a.yaml", "x: !!python/object/apply:os.system []"),
        ("a.yaml", "a: 1\na: 2"),
        ("a.toml", "a = 1\na = 2"),
        ("a.csv", "password,name\na,b"),
    ],
)
def test_rejected_format(filename, content):
    assert not memory.describe(filename, content.encode(), "rev", "name")


def test_scalar_links_are_unambiguous():
    def records(name, text):
        return memory.describe(name, text.encode(), "rev", "Mars")

    rows = records("car.json", '{"name":"Mars","engine_id":"E4"}') + records(
        "engine.yaml", "id: E4\nkind: hybrid"
    )
    sources.links(rows, "Mars")
    assert {x["path"] for x in rows if x.get("linked")} == {"car.json", "engine.yaml"}
    for x in rows:
        x.pop("linked", None)
    rows += records("other.toml", 'id = "E4"')
    sources.links(rows, "Mars")
    assert not any(x.get("linked") for x in rows)


@host
@run
async def test_smart_question_selects_strata_but_old_auto_does_not(e):
    e.daemon = True
    e.register(e.cwd, "demo")
    (e.cwd / "decisions.md").write_text("SQLite WAL")
    commit(e.cwd)
    e.cfg.local_order = False
    peer = Responder(make(e))
    with patch.object(sm, "command", side_effect=peer.command):
        query = "Как используется SQLite?"
        await ask(e, query=query, auto=True, auto_answer=False)
        await ask(e, query="SQLite")
        assert peer.posts == 0
        result = await ask(e, query=query)
        assert peer.posts == 1 and result["route"] == {
            "strata": "REPLIED",
            "result": "ANSWER",
        }
        assert result["answer"]["citations"][0]["path"] == "decisions.md"


@host
@run
async def test_question_waits_for_same_project_index(e):
    prepare(e)
    began = asyncio.Event()
    release = asyncio.Event()

    original = memory.retrieve

    async def run_scan(*args):
        if not args[5]:
            return await original(*args)
        began.set()
        await release.wait()
        return {}

    with patch.object(memory, "retrieve", side_effect=run_scan):
        scan = asyncio.create_task(
            memory.search(e, "demo", memory.Search(query="index"), background=True)
        )
        await began.wait()
        read = asyncio.create_task(ask(e))
        await asyncio.sleep(0.01)
        assert not read.done()
        release.set()
        await scan
    assert (await read)["local_source"]


def test_relations_require_real_fields():
    rows = memory.describe(
        "car.json", b'{"name":"Mars","notes":"engine_id: E4"}', "rev", "Mars"
    ) + memory.describe("engine.yaml", b"id: E4", "rev", "Mars")
    sources.links(rows, "Mars")
    assert not any(row.get("linked") for row in rows)


@host
@run
async def test_pair_must_be_unambiguous(e):
    path, manifest = prepare(e)
    body = json.loads(manifest.read_text())
    for data in [
        TABLE + "| Г | Бензиновый | 30 |",
        TABLE + "\n" + TABLE,
        TABLE.replace("| --- | --- | --- |", "| hello | world | a |"),
        "~~~\n" + TABLE + "~~~",
    ]:
        path.write_text(data)
        body["files"]["new.md"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(body))
        result = await ask(e)
        assert result["answer"] == {"status": "INSUFFICIENT"}
