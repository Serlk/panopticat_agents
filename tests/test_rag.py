"""Synthetic Git, SQLite and mock transport. No subscriptions or live data."""

import json
from unittest.mock import patch

import httpx
import pytest

from worker import knowledge_socket, memory, rag, strata
from worker import strata_mode as sm

from .test_file_view import commit
from .test_memory import setup, vector
from .test_strata import answer
from .test_strata_mode import Inference, make
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


class Responder(Inference):
    def __init__(self, node):
        super().__init__(node)
        self.reply = {"answer": "Система использует SQLite WAL.", "sources": []}
        self.after = None
        self.request = None

    def http(self, request):
        response = super().http(request)
        if request.url.path != strata.CHAT:
            return response
        data = json.loads(request.content)
        assert (
            not data.get("tools") and data["response_format"]["type"] == "json_schema"
        )
        self.request = json.loads(data["messages"][-1]["content"])
        self.reply["sources"] = [
            {
                "source": next(
                    x["source"]
                    for x in self.request["evidence"]
                    if x["path"] == "decisions.md"
                ),
                "quote": "SQLite WAL",
            }
        ]
        if self.after:
            self.after()
        result = answer()
        result["choices"][0]["message"]["content"] = json.dumps(self.reply)
        return httpx.Response(200, json=result)


@host
@run
async def test_grounded_and_private(e):
    setup(e)
    e.daemon = True
    node = make(e)
    peer = Responder(node)
    e.cfg.local_order = False
    (e.cwd / "decisions.md").write_text("PRIVATE_DRAFT")
    req = {
        "project": "demo",
        "working": False,
        "query": "истории SQLite",
        "semantic": False,
        "generate": True,
    }
    with patch.object(sm, "command", side_effect=peer.command):
        result = await knowledge_socket.answer(e, {"version": 1, "search": req})
        assert peer.posts == 1 and result["answer"]["status"] == "ANSWER"
        source = result["answer"]["citations"][0]
        assert source == {
            "path": "decisions.md",
            "line": 1,
            "end_line": 1,
            "quote": "SQLite WAL",
        }
        assert all(x["path"] == "decisions.md" for x in peer.request["evidence"])
        assert "PRIVATE_DRAFT" not in json.dumps(peer.request)
        assert (
            not e.all() and not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        )
        assert "SQLite" not in json.dumps(e.events())
        for data in [
            {"working": True},
            {"evidence": "fake"},
            {"project": "foreign"},
            {"generate": "true"},
        ]:
            with pytest.raises(ValueError):
                await knowledge_socket.answer(e, {"version": 1, "search": req | data})
        e.cfg.allowed_projects["demo"].strata_readonly = False
        assert (await knowledge_socket.answer(e, {"version": 1, "search": req}))[
            "answer"
        ]["status"] == "DENIED"
        assert peer.posts == 1


@host
@run
async def test_unavailable_and_stale(e):
    setup(e)
    e.daemon = True
    e.cfg.local_order = False
    req = memory.Search(query="SQLite", generate=True, semantic=False)
    with pytest.raises(ValueError):
        await memory.search(e, "demo", req, client=True)
    with pytest.raises(ValueError):
        await memory.search(e, "demo", req, background=True)
    result = await memory.search(e, "demo", req)
    assert result["answer"]["status"] == "OFFLINE" and result["untrusted_matches"]
    peer = Responder(make(e))

    def advance():
        (e.cwd / "decisions.md").write_text("другая версия")
        commit(e.cwd)

    peer.after = advance
    with (
        patch.object(sm, "command", side_effect=peer.command),
        pytest.raises(ValueError, match="stale"),
    ):
        await memory.search(e, "demo", req)
    assert peer.posts == 1 and not e.memory_busy


@pytest.mark.parametrize(
    "source,quote,value",
    [
        (0, "speed 50", "50"),
        (1, "speed 50", "70"),
        (1, "speed 70", "70"),
        (True, "speed 50", "50"),
        (1, "speed 50", "token=fake-secret-value"),
    ],
)
def test_reject_forged_evidence(source, quote, value):
    docs = [{"path": "app.py", "line": 4, "end_line": 5, "text": "speed 50"}]
    with pytest.raises(ValueError):
        rag.checked(
            json.dumps(
                {"answer": value, "sources": [{"source": source, "quote": quote}]}
            ),
            docs,
        )


@host
@run
async def test_deep_semantic_evidence_and_cache(e):
    setup(e)
    line = "Колодки прижимаются к диску и замедляют машину."
    for name in ("guide.md", "brake.py"):
        (e.cwd / name).write_text("Не связанный текст.\n" * 41 + line)
    commit(e.cwd)

    async def embed(inputs):
        return [vector(x["task"] == "query" or "Колодки" in x["text"]) for x in inputs]

    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=embed),
    ):
        await memory.search(e, "demo", memory.Search(query="index"), background=True)
        cached = {x[0] for x in e.db.execute("SELECT digest FROM memory_vectors")}
        await memory.search(
            e, "demo", memory.Search(query="SQLite", action="decisions")
        )
        assert cached and cached.issubset(
            {x[0] for x in e.db.execute("SELECT digest FROM memory_vectors")}
        )
        result = await memory.search(
            e, "demo", memory.Search(query="Как остановить автомобиль?"), launcher=True
        )
        assert {x["path"] for x in result["untrusted_matches"]} == {
            "guide.md",
            "brake.py",
        }
        assert all(
            x["line"] <= 42 <= x["end_line"] and line in x["text"]
            for x in result["untrusted_matches"]
        )


@host
@run
async def test_other_project_and_excluded_paths(e):
    setup(e)
    e.daemon = True
    make(e)
    (e.cwd / "id_private.md").write_text("SQLite hidden")
    commit(e.cwd)
    pin, _, _, game = memory.scope(e, "demo", False)
    root = e.read_project("demo", shared=False)
    rows = [
        {"path": path, "line": 1, "text": "SQLite"}
        for path in (
            "id_private.md",
            "../outside.md",
            "link.md",
            "deny.md",
            "decisions.md",
        )
    ]
    assert [
        s["path"] for s in rag.excerpts(root, pin[4], game, strata_revision(root), rows)
    ] == ["decisions.md"]


def strata_revision(root):
    from worker.strata_access import revision

    return revision(root)[0]


@host
@run
async def test_change_during_preflight_prevents_post(e):
    setup(e)
    e.daemon = True
    e.cfg.local_order = False
    peer = Responder(make(e))

    def advance():
        peer.before_post = None
        (e.cwd / "decisions.md").write_text("stale")
        commit(e.cwd)

    peer.before_post = advance
    with (
        patch.object(sm, "command", side_effect=peer.command),
        pytest.raises(ValueError, match="stale"),
    ):
        await memory.search(e, "demo", memory.Search(query="SQLite", generate=True))
    assert peer.posts == 0 and not e.providers.options("strata").get("last_failure")


@host
@run
async def test_revocation_after_post_withholds_answer(e):
    setup(e)
    e.daemon = True
    e.cfg.local_order = False
    peer = Responder(make(e))
    peer.after = lambda: e.providers.save("strata-root/demo", revoked=True)
    with patch.object(sm, "command", side_effect=peer.command):
        report = await memory.search(
            e, "demo", memory.Search(query="SQLite", generate=True)
        )
    assert peer.posts == 1 and report["answer"] == {"status": "OFFLINE"}
    assert not e.providers.options("strata").get("last_failure")


@host
@run
async def test_exact_filename_has_priority_over_suffix(e):
    setup(e)
    r = await memory.search(e, "demo", memory.Search(query="app.py", semantic=False))
    assert r["untrusted_matches"][0]["path"] == "app.py"


@host
@run
async def test_cite_condition_after_signature(e):
    setup(e)
    e.daemon = True
    make(e)
    (e.cwd / "policy.py").write_text(
        "def allow():\n"
        + "    # context\n" * 11
        + "    if linked:\n        return False\n"
    )
    commit(e.cwd)
    root = e.read_project("demo", shared=False)
    evidence = rag.excerpts(
        root,
        (),
        False,
        strata_revision(root),
        [{"path": "policy.py", "line": 1, "text": "def allow():"}],
    )
    result = rag.checked(
        json.dumps(
            {
                "answer": "Links are refused.",
                "sources": [{"source": 1, "quote": "if linked: return False"}],
            }
        ),
        evidence,
    )
    assert result["citations"] == [
        {
            "path": "policy.py",
            "line": 13,
            "end_line": 14,
            "quote": "if linked: return False",
        }
    ]


@host
@run
async def test_bad_line_cannot_borrow_last_line_or_hide_other_references(e):
    setup(e)
    e.daemon = True
    make(e)
    root = e.read_project("demo", shared=False)
    bad = [
        {"path": "guide.md", "line": n, "text": "Тестирование"}
        for n in (0, -1, 3, True, None, "1")
    ]
    good = {"path": "guide.md", "line": 2, "text": "Тестирование"}
    evidence = rag.excerpts(root, (), False, strata_revision(root), bad + [good])
    assert [(s["line"], s["end_line"], s["text"]) for s in evidence] == [
        (2, 2, "Тестирование автомобиля")
    ]


@host
@run
async def test_invalid_line_does_not_spend_file_slots(e):
    setup(e)
    e.daemon = True
    make(e)
    root = e.read_project("demo", shared=False)
    fake = [
        {"path": path, "line": 0, "text": "invalid"}
        for path in ("app.py", "map.py", "decisions.md", "test_app.py")
    ]
    good = {"path": "guide.md", "line": 2, "text": "Тестирование"}
    with patch.object(
        rag.strata_access, "index", wraps=rag.strata_access.index
    ) as read:
        result = rag.excerpts(root, (), False, strata_revision(root), fake + [good])
    assert read.call_count == 1 and result[0]["path"] == "guide.md"
