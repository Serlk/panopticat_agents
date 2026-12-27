"""No inference service or provider is contacted by automated tests."""

import json
import socket
import struct
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from worker import local_encoder, local_order, server
from worker import memory as mem
from worker.center import ORIGIN, Access
from worker.engine import Engine

from .test_file_view import commit
from .test_order import add
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def setup(e):
    e.cfg.local_order = True
    add(e, "Проверить давление в колёсах")
    for path, text in {
        "guide.md": "# Тормозная система\nТестирование автомобиля",
        "decisions.md": "# Выбрали SQLite WAL для истории",
        "deny.md": "closedGuide",
        "secret.txt": "privateGuide",
        ".env": "secretGuide",
        "AGENTS.md": "agentGuide",
        "hidden.md": "password=synthetic-fixture",
        "map.py": "def tire_pressure():\n    pass",
    }.items():
        (e.cwd / path).write_text(text)
    (e.cwd / "link.md").symlink_to("guide.md")
    commit(e.cwd)
    (e.cwd / "unsaved.md").write_text("neverCommitted")
    e.cfg.allowed_projects["demo"].exclude = ["deny.md"]


def vector(first=True):
    return struct.pack("<256f", int(first), int(not first), *([0] * 254))


async def fake(inputs):
    return [
        vector("тормоз" in x["text"].lower() or x["task"] == "query") for x in inputs
    ]


@host
@run
async def test_local_hybrid_and_cache(e):
    setup(e)
    req = mem.Search(query="brakes")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=fake)) as mock,
    ):
        r = await mem.search(e, "demo", req)
        assert r["mode"] == "NPU" and r["untrusted_matches"][0]["path"] == "guide.md"
        texts = json.dumps(mock.await_args.args[0], ensure_ascii=False)
        for banned in (
            "closedGuide",
            "privateGuide",
            "secretGuide",
            "agentGuide",
            "synthetic-fixture",
            "neverCommitted",
            "link.md",
        ):
            assert banned not in texts
        assert r["indexed"] == r["total"]
        again = Engine(e.cfg, e.cwd)
        assert (await mem.search(again, "demo", req))["revision"] == r["revision"]
        assert len(mock.await_args.args[0]) == 1
        await mem.search(again, "demo", req, background=True)
        assert mock.await_count == 2
        e.cfg.allowed_projects["demo"].exclude.append("guide.md")
        assert not (await mem.search(e, "demo", req))["untrusted_matches"]
        assert not e.all()


@host
@run
async def test_busy_or_unavailable_keeps_exact_local(e):
    setup(e)
    req = mem.Search(query="tire_pressure")
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=TimeoutError)) as mock,
    ):
        async with local_order.NPU:
            r = await mem.search(e, "demo", req)
            assert r["mode"] == "BUSY" and mock.await_count == 0
        r = await mem.search(e, "demo", req)
        assert r["mode"] == "OFFLINE" and r["untrusted_matches"][0]["path"] == "map.py"
        assert not e.all()
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()


@host
@run
async def test_stale_after_inference(e):
    setup(e)

    async def stale(inputs):
        (e.cwd / "guide.md").write_text("new revision")
        commit(e.cwd)
        return await fake(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", stale),
    ):
        with pytest.raises(ValueError, match="stale"):
            await mem.search(e, "demo", mem.Search(query="brakes"))
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        assert not e.memory_busy


@host
@run
async def test_memory_mcp_scope(e):
    setup(e)
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    m = server.build(e)
    response = await m.call_tool(
        "memory_search", {"query": "SQLite", "action": "decisions", "semantic": False}
    )
    assert response[1]["untrusted_matches"][0]["kind"] == "decision"
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    with pytest.raises(ValueError, match="client denied"):
        await mem.search(
            e, "demo", mem.Search(query="guide", semantic=False), client=True
        )
    with pytest.raises(ValueError):
        await mem.search(e, "foreign", mem.Search(query="guide", semantic=False))
    with pytest.raises(ValueError):
        await mem.search(e, "demo", mem.Search(query="password=synthetic-fixture"))


@host
@run
async def test_control_only_and_scoped_skills(e):
    setup(e)
    auth = Access()
    app = FastAPI()
    mem.mount(app, e, auth, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        url = "/api/memory/demo"
        body = {
            "query": "tests",
            "action": "skills",
            "agent": "kimi",
            "semantic": False,
        }
        assert (await client.post(url, json=body)).status_code == 401
        for role in ["read", "control"]:
            cookie = auth.new()
            auth.pair({"code": auth.sessions[cookie]["code"], "role": role})
            client.cookies.set("pc_session", cookie)
            assert (await client.post(url, json=body)).status_code == 403
            headers = {"X-CSRF": auth.sessions[cookie]["csrf"]}
            r = await client.post(url, json=body, headers=headers)
            if role == "read":
                assert r.status_code == 403
            else:
                assert r.status_code == 200
                assert r.json()["untrusted_matches"][0]["scope"] == "kimi"
                body["agent"] = "codex"
                result = (await client.post(url, json=body, headers=headers)).json()
                assert all(x["scope"] != "kimi" for x in result["untrusted_matches"])


def test_wire_rejects_bad_requests():
    a, b = socket.socketpair()
    with a, b:
        inp = {"text": "hello", "task": "query"}
        for row in (
            [dict(inp, task="command")],
            [inp] * 33,
            [dict(inp, text="bad\nline")],
            [dict(inp, uri="file://bad")],
        ):
            a.sendall(json.dumps({"op": "memory-v1", "inputs": row}).encode() + b"\n")
            with pytest.raises(ValueError):
                local_encoder.receive(b)
    for blob in (bytes(1024), b"bad", struct.pack("<256f", *([float("nan")] * 256))):
        with pytest.raises(ValueError):
            mem.unpack(blob)


@host
@run
async def test_scoped_cleanup_and_unchanged_pass(e):
    setup(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=fake)),
    ):
        await mem.search(e, "demo", mem.Search(query="brakes"))
        await mem.advance(e)
        with patch.object(mem, "repository", side_effect=AssertionError("unchanged")):
            await mem.advance(e)
        e.db.execute("UPDATE registry SET archived=1")
        await mem.advance(e)
        for t in ("memory_scans", "memory_vectors"):
            assert not e.db.execute("SELECT 1 FROM " + t).fetchone()


@host
@run
async def test_commit_subjects_are_ui_only(e):
    setup(e)
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    req = mem.Search(query="Preview fixture", semantic=False)
    assert any(
        r["kind"] == "commit"
        for r in (await mem.search(e, "demo", req))["untrusted_matches"]
    )
    assert not any(
        r["kind"] == "commit"
        for r in (await mem.search(e, "demo", req, client=True))["untrusted_matches"]
    )


def test_deep_exact_symbol_and_document():
    code = "\n".join(f"def symbol_{i}(): pass" for i in range(90))
    assert mem.describe("api.py", code.encode(), "r", "symbol_76")[0]["line"] == 77
    assert mem.describe("guide.md", code.encode(), "r", "symbol_76")[0]["line"] == 77


def test_local_quantity_extraction():
    src = (
        '"sokol_turbo":{"name":"Сокол","slot":"engine",\n'
        '"wheel_watts":130000.,"peak_nm":245.}\n'
    )
    for q in [
        "сколько лошадей у сокола",
        "сколько лошадиных сил у сокола?",
        "Мощность двигателя Сокола",
        "sokol horsepower",
    ]:
        hits = mem.describe("parts.gd", src.encode(), "r", q)
        assert hits[0]["power"] == {
            "watts": 130000,
            "metric_hp": 176.8,
            "field": "wheel_watts",
        }
        assert hits[0]["line"] == 1
    doc = "Сокол, мощность двигателя 130 кВт"
    assert (
        mem.describe("test.md", doc.encode(), "r", "сколько л.с. у сокола?")[0][
            "power"
        ]["metric_hp"]
        == 176.8
    )
    for sample in [
        "Сокол 100 kW battery",
        "Сокол мощность 100 кВт / ч",
        "Сокол 245 Н·м",
        '"sokol": {\n# wheel_watts = 73550',
        '"sokol": {\n"other": {"wheel_watts":130000}',
        "Сокол power_w=100*20",
        "Сокол power_w=100, power_w=200",
        'Сокол\n"other": {"wheel_watts":130000}',
    ]:
        assert not any(
            "power" in h
            for h in mem.describe(
                "test.md", sample.encode(), "r", "сколько лошадей у сокола"
            )
        )


@host
@run
async def test_edited_power_profile_ui_only(e):
    setup(e)
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    path = e.cwd / "map.py"
    path.write_text(
        'profiles = {\n"sokol_turbo":{"name":"Сокол",\n"wheel_watts":130000.,"peak_nm":245.}}'
    )
    q = "сколько лошадей у сокола"
    req = mem.Search(query=q, working=True)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", new=AsyncMock(side_effect=fake)),
    ):
        result = await mem.search(e, "demo", req)
        assert result["working"] and result["mode"] == "NPU"
        hit = result["untrusted_matches"][0]
        assert hit["line"] == 2 and hit["power"]["metric_hp"] == 176.8
        assert "wheel_watts" in hit["excerpt"] and hit["path"] == "map.py"
        for table in ("memory_scans", "memory_vectors"):
            assert not e.db.execute("SELECT 1 FROM " + table).fetchone()
        with pytest.raises(ValueError, match="UI only"):
            await mem.search(e, "demo", req, client=True)
        with pytest.raises(ValueError, match="UI only"):
            await mem.search(e, "demo", req, background=True)
    assert not (await mem.search(e, "demo", mem.Search(query=q, semantic=False)))[
        "untrusted_matches"
    ]
    commit(e.cwd)
    assert (await mem.search(e, "demo", mem.Search(query=q, semantic=False)))[
        "untrusted_matches"
    ][0]["power"]
    r = await mem.search(e, "demo", mem.Search(query=q, semantic=False), client=True)
    assert "130000" not in json.dumps(r)


@host
@run
async def test_working_exclusions_and_index(e):
    from worker import trees

    setup(e)
    target = e.cwd / "guide.md"
    target.unlink()
    target.symlink_to(e.cwd / "unsaved.md")
    (e.cwd / "map.py").unlink()
    (e.cwd / "map.py").hardlink_to(e.cwd / "unsaved.md")
    (e.cwd / "decisions.md").write_text("neverCommitted")
    trees.git(e.cwd, "rm", "--cached", "decisions.md")
    for term in [
        "neverCommitted",
        "agentGuide",
        "closedGuide",
        "privateGuide",
        "synthetic-fixture",
    ]:
        assert not (
            await mem.search(
                e, "demo", mem.Search(query=term, semantic=False, working=True)
            )
        )["untrusted_matches"]


@host
@run
async def test_working_result_stale(e):
    await verify_change(e, False)


@host
@run
async def test_working_result_untracked(e):
    await verify_change(e, True)


async def verify_change(e, cached):
    from worker import trees

    setup(e)

    async def change(inputs):
        if cached:
            trees.git(e.cwd, "rm", "--cached", "guide.md")
        else:
            (e.cwd / "guide.md").write_text("edited")
        return await fake(inputs)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(mem, "embed", change),
        pytest.raises(ValueError, match="stale working"),
    ):
        await mem.search(e, "demo", mem.Search(query="brakes", working=True))


def test_quantity_owner_and_units():
    source = (
        '"k2":{"name":"Кедр 2","rated_kw":120,"mass_kg":900},\n'
        '"k":{"name":"Штатный дизель Кедра","wheel_watts":65000.0,"peak_nm":245.,"mass_kg":1100,"tank_l":60,"voltage_v":12,"max_kmh":80},'
    )

    def results(q, sample=source):
        return mem.describe("specs.gd", sample.encode(), "r", q)

    for query in (
        "сколько сил в кедре",
        "подскажи, сколько сил у кедра?",
        "мощность двигателя кедра",
    ):
        hits = results(query)
        assert hits[0]["line"] == 2 and hits[0]["power"]["metric_hp"] == 88.4
        assert sum("power" in h for h in hits) == 1
    for q, value, unit in [
        ("какой момент у кедра", 245, "Н·м"),
        ("сколько весит кедр", 1100, "кг"),
        ("напряжение кедра", 12, "В"),
        ("какая максимальная скорость у кедра", 80, "км/ч"),
        ("сколько литров в баке кедра", 60, "л"),
    ]:
        fact = results(q)[0]["quantity"]
        assert (fact["value"], fact["unit"]) == (value, unit)
    for q in [
        "сколько сил трения у кедра",
        "сколько ньютонов у кедра",
        "сколько литров у двигателя кедра",
        "сколько сил в соколе",
    ]:
        assert not any({"_facets", "quantity", "power"} & h.keys() for h in results(q))
    for sample in [
        '{"name":"Кедр","description":"mass_kg: 1500, estimated"}',
        '{"name":"Кедровый","mass_kg":200}',
        '{"name":"Кедр 2","mass_kg":200}',
        '{"name":"Кедр","mass_kg":200,"weight_kg":300}',
        '{"name":"Сокол","desc":"Кедр","mass_kg":1200}',
        '{"name":"Кедр","other":{"mass_kg":1200}}',
    ]:
        assert not any("quantity" in h for h in results("сколько весит кедр", sample))


def test_model_name_with_numeric_spec():
    src = (
        '"sokol_turbo":{"name":"Сокол · двигатель 2,0 Т","factory_only":true,\n'
        '"wheel_watts":130000.,"peak_nm":245.}'
    )
    for query in ("сколько сил у сокола", "сколько лошадей у сокола"):
        hit = mem.describe("parts.gd", src.encode(), "r", query)[0]
        assert hit["power"]["metric_hp"] == 176.8
