"""Real search and launcher projections, isolated Git, controlled embeddings and model replies."""

import json
from unittest.mock import patch

import pytest

from worker import answer_evidence as ae
from worker import knowledge_socket, memory, rag

from .test_file_view import commit
from .test_memory import vector
from .test_strata_mode import make
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def checked(query, answer, *quotes):
    rows = [{"line": i, "path": "guide.md", "text": q} for i, q in enumerate(quotes, 1)]
    return rag.checked(
        json.dumps(
            {
                "answer": answer,
                "sources": [{"source": i, "quote": q} for i, q in enumerate(quotes, 1)],
            }
        ),
        rows,
        query=query,
    )


@pytest.mark.parametrize(
    ("topic", "wrong"),
    [
        ("WAL", "WALLET"),
        ("SQLite", "SQLite3"),
        ("load_bridge", "unload_bridge"),
        ("parseURL", "parseURLText"),
        ("Б-12", "Б-125"),
        ("retry.py", "test_retry.py"),
        ("--no-cache", "--no-caches"),
        ("`bridge`", "bridges"),
    ],
)
def test_named_subject(topic, wrong):
    query = "Как настроить " + topic + "?"
    with pytest.raises(ValueError):
        checked(query, "Можно использовать настройки.", wrong + " settings")
    assert ae.names(query)
    assert (
        checked(query, "Можно использовать настройки.", topic + " settings")["status"]
        == "ANSWER"
    )


def test_partial_numbers_and_misattribution():
    for text, part in (
        ("T=150 kW", "50 kW"),
        ("T=-50 kW", "50 kW"),
        ("50.25 rpm", "25 rpm"),
        ("T=2.5", "T=2."),
        ("GET_WALLET", "WALL"),
    ):
        with pytest.raises(ValueError):
            ae.verified_span(text, part)
    for answer in [
        "TLS waits 90 ms.",
        "TLS waits 20 s.",
        "TLS waits 20 ms. HTTP waits 20 ms.",
        "SFTP waits 20 ms.",
    ]:
        with pytest.raises(ValueError):
            checked("TLS vs HTTP", answer, "TLS waits 20 ms", "HTTP waits 90 ms")
    assert (
        checked(
            "TLS vs HTTP",
            "TLS waits 20 ms. HTTP waits 90 ms.",
            "TLS waits 20 ms",
            "HTTP waits 90 ms",
        )["status"]
        == "ANSWER"
    )


def test_natural_language_paraphrase_and_rebinding():
    result = checked(
        "Как остановить автомобиль?",
        "Нажать на тормоз.",
        "Колодки прижимаются к диску и замедляют машину.",
    )
    assert result["status"] == "ANSWER"
    rows = [
        {"source": 1, "text": "Theme settings"},
        {"source": 2, "text": "Use SQLite WAL"},
    ]
    assert ae.relevant("Enable WAL", rows) == [rows[1] | {"source": 1}]
    assert rows[1]["source"] == 2
    assert not ae.relevant("Compare WAL and SSE", rows)


@host
@run
async def test_real_launcher_and_panel_reject_irrelevant_quote(e):
    e.daemon = True
    e.cfg.local_order = True
    e.register(e.cwd, "demo")
    make(e)
    dark = "Dark mode follows the system theme."
    query = "How do I enable WAL?"
    req = {
        "project": "demo",
        "query": query,
        "working": False,
        "semantic": True,
        "generate": True,
    }

    async def lookup():
        return await knowledge_socket.answer(e, {"version": 1, "search": req})

    async def embed(inputs):
        return [
            vector(row["task"] == "query" or "Dark mode" in row["text"])
            for row in inputs
        ]

    quote = dark

    async def consult(engine, pid, payload, valid, **kwargs):
        await kwargs["verify_revision"]()
        assert valid()
        docs = json.loads(payload["evidence"])
        assert [x["source"] for x in docs] == [1] and "WAL" in docs[0]["text"]
        obj = {
            "answer": "WAL follows the system theme."
            if quote == dark
            else "Enable WAL with a pragma.",
            "sources": [{"source": 1, "quote": quote}],
        }
        return {"status": "ok", "answer": json.dumps(obj)}

    guide = e.cwd / "settings.md"
    guide.write_text(dark)
    commit(e.cwd)
    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=embed),
        patch.object(rag.strata, "consult", side_effect=consult) as calls,
    ):
        wrong = await lookup()
        assert wrong["mode"] == "NPU" and any(
            "Dark mode" in r["text"] for r in wrong["hits"]
        )
        assert (
            wrong["answer"] == {"status": "INSUFFICIENT"}
            and wrong["route"]["strata"] == "SKIPPED"
        )
        calls.assert_not_awaited()
        guide.write_text(dark + "\nEnable WAL with a pragma.")
        commit(e.cwd)
        rejected = await lookup()
        assert rejected["answer"] == {"status": "UNVERIFIED"}
        assert "WAL follows" not in repr(rejected)
        panel = await memory.search(
            e, "demo", memory.Search(query=query, generate=True)
        )
        assert panel["answer"] == {"status": "UNVERIFIED"}
        quote = "Enable WAL with a pragma."
        accepted = await lookup()
        assert accepted["answer"]["status"] == "ANSWER"
        assert accepted["answer"]["citations"][0]["line"] == 2
        assert calls.await_count == 3


@pytest.mark.parametrize(
    ("claim", "quote"),
    [
        ("WAL is supported.", "WAL is unsupported."),
        ("WAL поддерживается.", "WAL не поддерживается."),
        ("WAL is enabled.", "WAL-mode is enabled."),
        ("TLS uses a 30 ms timeout.", "TLS keeps 30 ms logs and uses a 90 ms timeout."),
        ("TLS covers 30 km.", "TLS travels at 30 km/h."),
        ("TLS reaches 30 rpm.", "TLS reaches 30 mph."),
    ],
)
def test_conflicting_support(claim, quote):
    with pytest.raises(ValueError):
        checked(claim.split()[0], claim, quote)


def test_filename_and_negative():
    assert (
        checked("What timeout does guide.md specify?", "30 ms.", "Timeout is 30 ms.")[
            "status"
        ]
        == "ANSWER"
    )
    assert (
        checked("WAL?", "WAL is not supported.", "WAL is unsupported.")["status"]
        == "ANSWER"
    )
    assert ae.relevant(
        "How does settings.py work?",
        [{"path": "src/settings.py", "text": "Holds runtime preferences."}],
    )
    with pytest.raises(ValueError):
        ae.verified_span("WAL-mode settings", "WAL")


def test_no_crop_around_negation():
    with pytest.raises(ValueError):
        ae.verified_span("Do not enable WAL on replicas.", "enable WAL on replicas")
    with pytest.raises(ValueError):
        ae.verified_span("SQLite WAL не поддерживается.", "SQLite WAL")
    assert ae.verified_span("Not for replicas. Enable WAL here.", "Enable WAL") == 18
    assert (
        ae.verified_span(
            "Not for replicas Enable WAL here.", "Enable WAL", [(0, 1), (17, 2)]
        )
        == 17
    )
