"""Freshness, exact query support and bounded session continuity."""

from types import SimpleNamespace
from unittest.mock import patch

from worker import briefing, context, context_delta, profiles, rag_abstention

from .test_context_delta import chat, seed
from .test_file_view import commit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def test_prefer_whole_words(e):
    (e.cwd / "README.md").write_text("digital theme\n" * 10 + "debug\n")
    (e.cwd / "guide.md").write_text("Using Git.\n")
    commit(e.cwd)
    e.register(e.cwd, "demo")
    p = profiles.stored(e, "demo")[1]
    p.knowledge = ["README.md"]
    current = context.knowledge(e, p, "git")
    assert len(current["untrusted_matches"]) == 1
    match = current["untrusted_matches"][0]
    assert (
        match["path"] == "guide.md"
        and match["match"] == "whole"
        and not match["verified_document"]
    )
    p.verified_revision = current["revision"]
    assert not context.knowledge(e, p, "git")["untrusted_matches"][0][
        "verified_document"
    ]
    near = context.knowledge(e, p, "bug")["untrusted_matches"]
    assert near[0]["match"] == "substring" and near[0]["verified_document"]
    (e.cwd / "guide.md").write_text("Changed.\n")
    commit(e.cwd)
    assert not context.knowledge(e, p, "bug")["untrusted_matches"][0][
        "verified_document"
    ]


def test_receipt_chain_eviction(e):
    options = context_delta.ContextOptions(chat_ref="chat-0123456789ab")
    binding = (b"chat", "pin", "rev", 0)

    def step(key, item):
        op = options.model_copy(update={"previous_receipt": key})
        return context_delta.deliver(e, op, binding, [{"name": item}])

    with patch.object(context_delta, "MAX_REFERENCES", 2):
        _, a, _ = step(None, "alice")
        _, b, _ = step(a, "bob")
        result, c, resume = step(b, "alice")
        assert not result and resume
        _, d, _ = step(c, "carol")
        assert step(d, "bob")[0] == [{"name": "bob"}]
        assert step(a, "bob")[0] == [{"name": "bob"}]
        assert "alice" not in repr(e.context_receipts)


@host
@run
async def test_real_navigation_receipt_chain(e):
    seed(e)
    ref = chat(e)

    async def lookup(query, previous=None):
        data = await briefing.lookup(
            e,
            "demo",
            query,
            "context",
            False,
            1,
            options=context_delta.ContextOptions(
                chat_ref=ref, previous_receipt=previous
            ),
        )
        return (
            data["untrusted_matches"],
            data["context"]["receipt"],
            data["context"]["coverage"],
        )

    first, a, details = await lookup("load_bridge")
    assert first and details["name_anchor"] and not details["weak_overlap"]
    _, b, _ = await lookup("drain_output", a)
    repeated, c, coverage = await lookup("load_bridge", b)
    assert not repeated and coverage["reused_references"] == 1
    with patch.object(briefing.atlas, "epoch", return_value=9):
        again, _, _ = await lookup("load_bridge", c)
        assert again == first


def test_evidence_tracks_only_selected():
    def row(word, score, path="doc.md"):
        return {
            "text": word,
            "kind": "doc",
            "path": path,
            "symbol": "",
            "line": 1,
            "end_line": 1,
            "cosine": score,
        }

    q = "packaging translations"
    hits = briefing.rank(
        [row("translations", 0.34), row("packaging", 0.3, "other.md")], q
    )
    selected = []
    result = briefing.pack(hits, 1, 900, selected=selected)
    assert len(result) == len(selected) == 1
    report = briefing.evidence(q, selected)
    assert (
        report["weak_overlap"]
        and report["selected_groups"] == 1
        and report["query_groups"] == 2
    )
    assert not briefing.evidence(q, hits)["weak_overlap"]
    assert not briefing.evidence(q, briefing.rank([row("translations", 0.48)], q))[
        "weak_overlap"
    ]
    assert not briefing.evidence(
        q, briefing.rank([row("translations", 0.2, "translations.py")], q)
    )["weak_overlap"]
    selected[0].pop("cosine")
    assert not briefing.evidence(q, selected)["weak_overlap"]


def test_guard_counts_all_outcomes():
    good = briefing.memory.sha("a.py")[:48]
    positive = SimpleNamespace(no_answer=False, relevance={"a.py": 1})
    negative = SimpleNamespace(no_answer=True, relevance={})
    found = SimpleNamespace(ids=[good])
    wrong = SimpleNamespace(ids=["bad"])
    nothing = SimpleNamespace(ids=[])
    metrics = rag_abstention.transitions(
        [positive, positive, positive, negative, negative],
        {
            "current": [found, found, wrong, wrong, nothing],
            "guarded": [found, nothing, nothing, nothing, nothing],
        },
    )
    assert metrics == {
        "baseline_answered": 2,
        "lost_relevant": 1,
        "removed_wrong": 1,
        "prevented_false_hits": 1,
    }


def test_inflections_are_one_signal():
    q = "cache caches failure"
    selected = briefing.rank(
        [
            {
                "text": "cache",
                "kind": "doc",
                "path": "notes.md",
                "symbol": "",
                "line": 1,
                "end_line": 1,
                "cosine": 0.2,
            }
        ],
        q,
    )
    report = briefing.evidence(q, selected)
    assert (
        report["weak_overlap"]
        and report["selected_groups"] == 1
        and report["query_groups"] == 2
    )


@host
@run
async def test_brief_mcp_scope_and_delta(e):
    from worker import server

    seed(e)
    tool = server.build(e)
    ref = chat(e)

    async def lookup(ref, receipt=None):
        opts = {"chat_ref": ref, "brief": True, "previous_receipt": receipt}
        return (
            await tool.call_tool(
                "memory_search",
                {
                    "query": "load_bridge",
                    "action": "context",
                    "semantic": False,
                    "context_options": opts,
                },
            )
        )[1]

    initial = await lookup(ref)
    assert set(initial["context"]) == {"receipt"}
    old = initial["context"]["receipt"]
    repeated = await lookup(ref, old)
    assert not repeated["untrusted_matches"]
    assert repeated["context"]["reused"] == len(initial["untrusted_matches"]) > 0
    assert (
        repeated["revision"] == initial["revision"]
        and repeated["project"] == initial["project"]
    )
    assert e.db.execute("SELECT sum(empty) FROM rag_patterns").fetchone()[0] == 0
    changed = await lookup(chat(e, turn="different-turn"), old)
    assert (
        changed["context"]["reset"]
        and changed["untrusted_matches"] == initial["untrusted_matches"]
    )
    assert "reused" not in changed["context"]


def test_brief_keeps_weak_warning():
    r = {
        "context": {
            "receipt": "abc",
            "coverage": {"weak_overlap": True, "reused_references": 0},
            "receipt_status": "accepted",
        },
        "limited": True,
        "untrusted_matches": [{"symbol": "weak"}],
    }
    assert context_delta.compact(r) == r | {
        "context": {"receipt": "abc", "weak_overlap": True}
    }


def test_preserve_distinct_review_references():
    # Separate analysis runs can disagree about the same source location.
    rows = [
        {
            "path": "contract.md",
            "kind": "verified",
            "symbol": "",
            "line": 1,
            "end_line": 1,
            "text": "restore_cache",
            "refs": [],
            "fact": f"constraint {i}",
            "source": str(i),
        }
        for i in range(2)
    ]
    rows.append(rows[0].copy())
    hits = briefing.rank(rows, "restore_cache")
    for action in ("context", "anchors"):
        selected = []
        output = briefing.pack(hits, 6, 2400, action, selected=selected)
        assert len(output) == len(selected) == 2
        assert {(r["task_id"], r["verified_result"]) for r in output} == {
            ("0", "constraint 0"),
            ("1", "constraint 1"),
        }
        assert output == [briefing.projection(r, action) for r in selected]
        assert (
            len(
                briefing.pack(
                    hits, 6, len(briefing.encode(output).encode()) - 1, action
                )
            )
            == 1
        )


def test_preserve_same_name_distinct_definitions():
    rows = [
        {
            "path": f"{n}/adapter.py",
            "kind": "code",
            "symbol": "restore_cache",
            "line": 2,
            "end_line": 4,
            "text": "restore_cache timeout",
            "refs": ["load"],
        }
        for n in ("откат", "core")
    ]
    rows.append(rows[0] | {"end_line": 6})
    rows.append(rows[0].copy())
    for action in ("context", "anchors", "symbol", "dependencies"):
        hits = briefing.rank(rows, "restore_cache", action)
        expected = [briefing.projection(r, action) for r in rows[:3]]
        cost = len(briefing.encode(expected).encode())
        packed = briefing.pack(hits, 8, cost, action)
        assert len(packed) == 3
        assert all(r in packed for r in expected)
        assert len(briefing.encode(packed).encode()) == cost
        assert len(briefing.pack(hits, 8, cost - 1, action)) == 2


def test_literal_beats_weak_neighbor_under_count_limit():
    rows = [
        {
            "path": f"{n}/adapter.py",
            "kind": "code",
            "symbol": "restore_cache",
            "line": 2,
            "end_line": 4,
            "text": "restore_cache timeout",
            "refs": [],
        }
        for n in ("core", "rollback")
    ]
    rows.append(
        {
            "path": "guide.md",
            "kind": "doc",
            "symbol": "",
            "line": 1,
            "end_line": 2,
            "text": "maintenance",
            "cosine": 0.49,
            "refs": [],
        }
    )
    hits = briefing.rank(rows, "restore_cache")
    assert len(hits) == 3
    assert {row["path"] for row in briefing.pack(hits, 2, 900)} == {
        "core/adapter.py",
        "rollback/adapter.py",
    }
