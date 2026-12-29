import re
from unittest.mock import patch

import pytest

from worker import board, briefing, context_delta, registry, server

from .test_atlas import setup
from .test_file_view import commit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def chat(e, session="test-session", turn="test-turn"):
    registry.session(e, "demo", session)
    card = board.observe(e, "demo", session, turn, "TURN_STARTED", None)
    return "chat-" + card["task_id"].removeprefix("turn-")


def seed(e):
    setup(e)
    (e.cwd / "devices.py").write_text("def load_bridge():\n    return map_port()\n")
    (e.cwd / "io_map.py").write_text("def map_port():\n    return drain_output()\n")
    (e.cwd / "output.py").write_text("def drain_output():\n    return 17\n")
    commit(e.cwd)


async def query(m, chat_ref, receipt=None, *, level="compact", deps=False):
    return (
        await m.call_tool(
            "memory_search",
            {
                "action": "context",
                "query": "load_bridge",
                "semantic": False,
                "limit": 6,
                "context_options": {
                    "chat_ref": chat_ref,
                    "level": level,
                    "previous_receipt": receipt,
                    "include_dependencies": deps,
                },
            },
        )
    )[1]


@host
@run
async def test_mcp_compatibility_and_progressive_expansion(e):
    seed(e)
    session = chat(e)
    m = server.build(e)
    old = (
        await m.call_tool(
            "memory_search",
            {"action": "context", "query": "load_bridge", "semantic": False},
        )
    )[1]
    assert "context" not in old
    first = await query(m, session)
    assert first["untrusted_matches"] == old["untrusted_matches"]
    context = first["context"]
    assert re.fullmatch("[a-f0-9]{32}", context["receipt"])
    assert context["coverage"]["budget_bytes"] == 900
    assert context["coverage"]["ready_files"] >= 3
    assert context["coverage"]["matched_query_terms"] > 0
    second = await query(m, session, context["receipt"], level="expanded", deps=True)
    stats = second["context"]["coverage"]
    assert second["context"]["receipt_status"] == "accepted"
    assert stats["budget_bytes"] == 6400
    assert stats["reused_references"] == 1
    assert stats["selected_bytes"] > stats["sent_bytes"]
    assert stats["dependency_references"] == 1
    assert second["untrusted_matches"] == [
        {
            "kind": "code",
            "path": "io_map.py",
            "line": 1,
            "end_line": 2,
            "symbol": "map_port",
            "reference_from": {"path": "devices.py", "line": 1},
        }
    ]
    third = await query(
        m, session, second["context"]["receipt"], level="expanded", deps=True
    )
    assert third["untrusted_matches"] == []
    assert third["context"]["coverage"]["reused_references"] == 2
    assert "load_bridge" not in repr(e.context_receipts)
    assert context["receipt"] not in str(e.events())
    assert e.db.execute("SELECT sum(empty) FROM rag_patterns").fetchone()[0] == 0


@host
@run
async def test_mcp_scope_revocation_and_revision(e):
    seed(e)
    session = chat(e)
    m = server.build(e)
    first = await query(m, session)
    receipt = first["context"]["receipt"]
    foreign = await query(m, chat(e, turn="another-turn"), receipt)
    assert foreign["context"]["receipt_status"] == "reset"
    assert foreign["untrusted_matches"] == first["untrusted_matches"]

    (e.cwd / "other.py").write_text("def sample():\n    return 3\n")
    commit(e.cwd)
    later = await query(m, session, receipt)
    assert later["context"]["receipt_status"] == "reset"
    assert later["untrusted_matches"]
    assert later["revision"] != first["revision"]
    e.cfg.allowed_projects["demo"].providers = ["kimi"]
    with pytest.raises(ValueError, match="client denied"):
        await briefing.lookup(
            e,
            "demo",
            "load_bridge",
            "context",
            False,
            6,
            options=context_delta.ContextOptions(
                chat_ref=session, previous_receipt=receipt
            ),
        )


@host
@run
async def test_ambiguous_and_excluded_dependency(e):
    seed(e)
    (e.cwd / "duplicate.py").write_text("def map_port():\n    return 12\n")
    commit(e.cwd)
    session = chat(e)
    m = server.build(e)
    ambiguous = await query(m, session, deps=True)
    assert ambiguous["context"]["coverage"]["dependency_references"] == 0
    e.cfg.allowed_projects["demo"].exclude = ["duplicate.py", "io_map.py"]
    denied = await query(m, session, deps=True)
    assert denied["context"]["coverage"]["dependency_references"] == 0
    e.cfg.allowed_projects["demo"].exclude = ["duplicate.py"]
    allowed = await query(m, session, deps=True)
    assert allowed["context"]["coverage"]["dependency_references"] == 1


def test_receipt_memory_limits_and_binding(e):
    options = context_delta.ContextOptions(chat_ref="chat-0123456789ab")
    binding = (b"test-chat", "test-snapshot", "test-revision")
    payload = [{"symbol": "unchanged"}]
    with patch.object(context_delta.time, "monotonic", return_value=5):
        _, old, accepted = context_delta.deliver(e, options, binding, payload)
    assert not accepted
    options = options.model_copy(update={"previous_receipt": old})
    with patch.object(context_delta.time, "monotonic", return_value=6):
        result, _, accepted = context_delta.deliver(
            e, options, binding, [{"symbol": "changed"}]
        )
        assert accepted and result == [{"symbol": "changed"}]
        result, _, accepted = context_delta.deliver(
            e, options, (b"other-chat", *binding[1:]), payload
        )
        assert not accepted and result == payload
    with patch.object(
        context_delta.time, "monotonic", return_value=5 + context_delta.TTL_SECONDS
    ):
        result, _, accepted = context_delta.deliver(e, options, binding, payload)
        assert not accepted and result == payload
        for _ in range(context_delta.MAX_RECEIPTS + 1):
            context_delta.deliver(e, options, binding, payload)
    assert len(e.context_receipts) == context_delta.MAX_RECEIPTS


@host
@run
async def test_dependency_expansion_revalidates_access(e):
    seed(e)
    options = context_delta.ContextOptions(chat_ref=chat(e), include_dependencies=True)
    original = briefing.dependency_candidates

    async def revoke(*args):
        result = await original(*args)
        assert result
        e.cfg.allowed_projects["demo"].providers = ["kimi"]
        return result

    with (
        patch.object(briefing, "dependency_candidates", side_effect=revoke),
        pytest.raises(ValueError, match="client denied"),
    ):
        await briefing.lookup(
            e, "demo", "load_bridge", "context", False, 6, options=options
        )
    assert not hasattr(e, "context_receipts")
