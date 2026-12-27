from unittest.mock import AsyncMock, patch

import pytest

from worker import atlas, local_order, memory, structure
from worker.engine import Engine

from .test_file_view import commit
from .test_memory import fake
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def setup(e):
    e.daemon = True
    e.cfg.local_order = True
    e.cfg.allowed_projects["demo"].providers = ["codex", "kimi"]
    e.register(e.cwd, "demo")


def test_parser_languages():
    examples = {
        "a.py": "def push(x):\n return motor(x)",
        "a.gd": "func push(x):\n  motor(x)\n",
        "a.ts": "export function push(){motor()}",
        "a.js": "export const push=()=>motor()",
        "a.rs": "fn push(){motor();}",
        "a.cpp": "void push(){motor();}",
        "a.c": "void push(){motor();}",
    }
    out = structure.extract({k: v.encode() for k, v in examples.items()})
    assert all(
        out[n][0]["symbol"] == "push" and "motor" in out[n][0]["refs"] for n in examples
    )
    assert not structure.extract({"x.py": b"password=synthetic-fixture"})


@host
@run
async def test_incremental(e):
    setup(e)
    for i in range(310):
        (e.cwd / f"unit{i:03d}.py").write_text(f"def vector{i}(): return 42")
    (e.cwd / "deny.py").write_text("password=synthetic-fixture")
    (e.cwd / "secret.py").write_text("def ignore(): pass")
    (e.cwd / "AGENTS.md").write_text("private")
    (e.cwd / "link.py").symlink_to("app.py")
    (e.cwd / "note.md").write_text("# Unique manual title\nDo not store raw text")
    commit(e.cwd)
    assert await atlas.sweep(e) == "demo"
    assert (
        e.db.execute("SELECT COUNT(*) FROM rag_files WHERE state='pending'").fetchone()[
            0
        ]
        > 240
    )
    while await atlas.refresh(e, "demo"):
        pass
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM rag_units WHERE symbol='vector309'"
        ).fetchone()[0]
        == 1
    )
    assert not e.db.execute(
        "SELECT 1 FROM rag_units WHERE path IN ('secret.py','deny.py','link.py','AGENTS.md')"
    ).fetchone()
    assert "Unique manual title" not in repr(
        [tuple(r) for r in e.db.execute("SELECT * FROM rag_units")]
    )
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", new=AsyncMock(side_effect=fake)),
    ):
        assert await atlas.fill(e, "demo") == 24
    e2 = Engine(e.cfg, e.cwd)
    e2.daemon = True
    with patch.object(atlas, "parse_page", side_effect=AssertionError):
        assert await atlas.refresh(e2, "demo") == 0
    (e.cwd / "unit309.py").write_text("def another(): pass")
    (e.cwd / "unit308.py").unlink()
    commit(e.cwd)
    assert await atlas.refresh(e, "demo") == 1
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM rag_units WHERE vector IS NOT NULL"
        ).fetchone()[0]
        == 24
    )
    assert not e.db.execute(
        "SELECT 1 FROM rag_units WHERE symbol IN ('vector309','vector308')"
    ).fetchone()
    e.cfg.allowed_projects["demo"].exclude = ["unit001.py"]
    await atlas.refresh(e, "demo")
    assert not e.db.execute(
        "SELECT 1 FROM rag_files WHERE path='unit001.py'"
    ).fetchone()
    e.db.execute("UPDATE registry SET archived=1")
    e.rag_due.clear()
    await atlas.sweep(e)
    assert not e.db.execute("SELECT * FROM rag_units").fetchone()


@host
@run
async def test_stale_vectors(e):
    setup(e)
    await atlas.refresh(e, "demo")

    async def stale(rows):
        (e.cwd / "app.py").write_text("def change():pass")
        commit(e.cwd)
        return await fake(rows)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", stale),
        pytest.raises(ValueError, match="stale"),
    ):
        await atlas.fill(e, "demo")
    assert not e.db.execute(
        "SELECT 1 FROM rag_units WHERE vector IS NOT NULL"
    ).fetchone()


@host
@run
async def test_single_refresh_and_parser_fallback(e):
    import asyncio
    import subprocess

    setup(e)
    with (
        patch.object(
            structure,
            "parse",
            side_effect=lambda docs: (
                (_ for _ in ()).throw(subprocess.TimeoutExpired("parser", 1))
                if docs
                else []
            ),
        ) as parser,
        patch.object(atlas, "manifest", wraps=atlas.manifest) as manifest,
    ):
        await asyncio.gather(atlas.refresh(e, "demo"), atlas.refresh(e, "demo"))
        assert manifest.call_count == 1 and parser.call_count <= 2
        assert not e.db.execute(
            "SELECT 1 FROM rag_files WHERE state='pending'"
        ).fetchone()
        assert e.db.execute("SELECT 1 FROM rag_units WHERE path='app.py'").fetchone()
