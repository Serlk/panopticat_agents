"""Decision source references from synthetic Git objects and operator replay only."""

import json
from unittest.mock import patch

from worker import experience as ex
from worker import lab_replay, trees

from .test_file_view import commit
from .test_profiles import put
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

PATH = "docs/adr/003.md"


def save(e, body, version=0):
    path = e.cwd / PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    commit(e.cwd)
    rev = trees.head(e.cwd)
    put(e, text=f'knowledge=["{PATH}"]\nverified_revision="{rev}"', version=version)
    return rev


async def read(e, token=None):
    resume = lab_replay.resume(token, None)
    return await ex.async_snapshot(
        e, "demo", before=resume.get("before"), replay=resume
    )


@host
@run
async def test_same_time_cut_uses_profile_publication(e):
    first = save(e, "# One\n## Rationale\nfirst private line\n")
    second = save(e, "# Two\n## Alternatives\nsecond private line\n", 1)
    e.db.execute("UPDATE profiles SET at=100 WHERE project='demo'")
    e.db.execute("UPDATE events SET timestamp=100 WHERE event_type='PROFILE_UPDATED'")
    history = await read(e)
    events = [row for row in history["timeline"] if row["event"] == "PROFILE_UPDATED"]
    assert [r["profile_version"] for r in events] == [2, 1]
    past = await read(e, events[-1]["event_cursor"])
    assert past["profile_version"] == 1
    assert past["entries"][0]["revision"] == first
    doc = past["decisions"][0]
    assert doc["sections"] == [{"kind": "rationale", "line": 2, "end": 3}]
    assert (
        doc["revision"] == first
        and doc["path"] == PATH
        and doc["digest"] == past["entries"][0]["files"][0]["digest"]
    )
    assert history["decisions"][0]["revision"] == second
    assert history["decisions"][0]["sections"][0]["kind"] == "alternatives"
    assert "private line" not in json.dumps([past, history])
    assert not any(row["id"] == events[0]["id"] for row in past["timeline"])
    put(e, text="knowledge=[]", version=2)
    assert not (await ex.async_snapshot(e, "demo", before=100, replay={}))["decisions"]


@host
@run
async def test_historical_blob_only_and_no_content_on_semantic_reads(e):
    rev = save(
        e,
        "# Hidden title\n~~~md\n## Decision\n~~~\n## Ограничения\nprivate marker\n## Последствия\nOne\n",
    )
    (e.cwd / PATH).write_text("# Changed\n## Alternatives\nTwo\n")
    commit(e.cwd)
    from worker import git_safe

    calls = []
    git = git_safe.Git.git

    def track(self, *args, **kw):
        if args[0] == "cat-file":
            calls.append(args)
        return git(self, *args, **kw)

    with patch.object(git_safe.Git, "git", track):
        assert "decisions" not in await ex.async_snapshot(e, "demo")
        assert "decisions" not in ex.snapshot(e, "demo")
        assert not calls
        history = await read(e)
    doc = history["decisions"][0]
    assert calls == [("cat-file", "--batch")]
    assert doc["revision"] == rev and doc["freshness"] == "STALE"
    assert doc["sections"] == [
        {"kind": "constraints", "line": 5, "end": 6},
        {"kind": "consequences", "line": 7, "end": 8},
    ]
    assert "Hidden title" not in str(history) and "private marker" not in str(history)
    e.cfg.allowed_projects["demo"].exclude = [PATH]
    assert not (await read(e))["decisions"]


@host
@run
async def test_profile_events_are_evidence_not_just_a_timestamp(e):
    save(e, "## Context\nhello\n")
    v = await read(e)
    assert len(v["decisions"]) == 1
    e.db.execute(
        "UPDATE events SET sanitized_payload=json_set(sanitized_payload,'$.digest','broken') WHERE event_type='PROFILE_UPDATED'"
    )
    v = await read(e)
    assert not v["decisions"] and v["profile_version"] == 0 and not v["entries"]


@host
@run
async def test_profile_not_yet_published_and_lab_before_equal_timestamp(e):
    from .test_lab_replay import lab

    save(e, "## Decision\ntext\n")
    e.db.execute("UPDATE profiles SET at=100 WHERE project='demo'")
    e.db.execute("UPDATE events SET timestamp=120 WHERE event_type='PROFILE_UPDATED'")
    assert not (await ex.async_snapshot(e, "demo", before=110, replay={}))["decisions"]
    sequence = lab(e, 120, "before-profile")
    history = await read(e)
    mark = next(r for r in history["timeline"] if r["id"] == sequence)
    sliced = await read(e, mark["event_cursor"])
    assert not sliced["decisions"] and sliced["profile_version"] == 0


@host
@run
async def test_unverified_hidden_unlisted_and_symlink_not_inspected(e):
    (e.cwd / "adr").mkdir()
    (e.cwd / "adr/unlisted.md").write_text("## Decision\nbody")
    (e.cwd / "adr/link.md").symlink_to("unlisted.md")
    (e.cwd / "adr/current.md").write_text("## Context\nbody")
    commit(e.cwd)
    put(e, text='knowledge=["adr/link.md","adr/current.md"]')
    assert not (await read(e))["decisions"]
    rev = trees.head(e.cwd)
    put(e, text=f'knowledge=["adr/current.md"]\nverified_revision="{rev}"', version=1)
    assert [r["path"] for r in (await read(e))["decisions"]] == ["adr/current.md"]


def test_outline_is_bounded_and_skips_examples():
    from worker.decision_history import MAX_SECTIONS, outline

    result = outline(
        "<!--\n## Decision\n-->\n    ## Decision\n````md\n```\n## Decision\n````\n## Обоснование\nwhy\n### unrelated\ntext\n"
        + ("## Context\n" * (MAX_SECTIONS + 1))
    )
    assert result["limited"] and len(result["sections"]) == MAX_SECTIONS
    assert result["sections"][0] == {"kind": "rationale", "line": 9, "end": 10}
    assert all(r["kind"] != "decision" for r in result["sections"])


def test_private_incomplete_and_large_blobs():
    from unittest.mock import Mock

    import pytest

    from worker import decision_history as decisions
    from worker import file_view

    git = Mock()
    oid = "a" * 40
    body = b"## Decision\n" + b"-----BE" + b"GIN PRIVATE KEY-----"
    raw = f"{oid} blob {len(body)}\n".encode() + body + b"\n"
    git.git.return_value = raw
    assert decisions.inspect(git, "e" * 40, {oid: len(body)}) == {
        oid: {"status": "UNAVAILABLE"}
    }
    for bad in (raw[:-1], raw + b"x", raw[1:]):
        git.git.return_value = bad
        with pytest.raises(ValueError):
            decisions.inspect(git, "e" * 40, {oid: len(body)})
    git.reset_mock()
    with patch.object(decisions, "MAX_BATCH", 3):
        assert decisions.inspect(
            git, "e" * 40, {oid: file_view.PREVIEW + 1, "b" * 40: 4}
        ) == {oid: {"status": "TOO_LARGE"}, "b" * 40: {"status": "LIMITED"}}
    git.git.assert_not_called()


@host
@run
async def test_preview_revocation_during_git_read_or_changed_profile(e):
    import httpx
    from fastapi import FastAPI

    from worker import file_view
    from worker.center import ORIGIN, Access

    rev = save(e, "## Decision\nnot for revoked readers\n")
    access = Access()
    app = FastAPI()
    file_view.mount(app, e, access, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        cookie = access.desktop_session()["cookie"]
        client.cookies.set("pc_session", cookie)
        url = "/api/project-files/demo"
        params = {"revision": rev, "path": PATH, "decision_profile": 1}
        assert (await client.get(url, params=params)).json()["status"] == "TEXT"
        assert (
            await client.get(url, params=params | {"path": "app.py"})
        ).status_code == 409

        async def change(fn, *args):
            data = fn(*args)
            e.cfg.allowed_projects["demo"].exclude = [PATH]
            return data

        with patch("worker.file_view.asyncio.to_thread", change):
            r = await client.get(url, params=params)
            assert r.status_code == 409 and "revoked readers" not in r.text
        e.cfg.allowed_projects["demo"].exclude = []

        async def logout(fn, *args):
            data = fn(*args)
            access.sessions.pop(cookie, None)
            return data

        with patch("worker.file_view.asyncio.to_thread", logout):
            assert (await client.get(url, params=params)).status_code == 401
        client.cookies.set("pc_session", access.desktop_session()["cookie"])
        put(e, text="knowledge=[]", version=1)
        assert (await client.get(url, params=params)).status_code == 409


@host
@run
async def test_existing_task_output_with_published_profile(e):
    from .test_output_history import history
    from .test_task_outputs import edit

    put(e, text="priority=1")
    e.db.execute("UPDATE profiles SET at=100 WHERE project='demo'")
    await edit(e, "sample output")
    link = (await history(e))[0]["output"]
    result = lab_replay.read_output(e, "demo", link["event"], link["ref"], 0)
    assert result["output"] == "sample output"


@host
@run
async def test_history_after_project_rename_preserves_original_tag(e):
    from worker import profiles

    previous = e.register(e.cwd, watch=True)
    profiles.change(
        e,
        previous,
        f'schema_version=1\nproject_id="{previous}"\npriority=2',
        0,
        commit=True,
    )
    before = e.db.execute(
        "SELECT sanitized_payload FROM events WHERE event_type='PROFILE_UPDATED'"
    ).fetchone()[0]
    assert e.register(e.cwd, "demo") == "demo"
    view = await read(e)
    assert view["profile_version"] == 1
    assert any(r["event"] == "PROFILE_UPDATED" for r in view["timeline"])
    assert (
        before
        == e.db.execute(
            "SELECT sanitized_payload FROM events WHERE event_type='PROFILE_UPDATED'"
        ).fetchone()[0]
    )
    e.db.execute("UPDATE profiles SET body=replace(body,'priority = 2','priority = 3')")
    assert (await read(e))["profile_version"] == 0


@host
@run
async def test_commit_during_preview_is_not_current(e):
    import httpx
    from fastapi import FastAPI

    from worker import file_view
    from worker.center import ORIGIN, Access

    rev = save(e, "## Decision\npreceding commit\n")
    access = Access()
    app = FastAPI()
    file_view.mount(app, e, access, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        client.cookies.set("pc_session", access.desktop_session()["cookie"])
        params = {"revision": rev, "path": PATH, "decision_profile": 1}
        original = file_view.read_snapshot

        def advance(*args):
            data = original(*args)
            assert data["status"] == "TEXT"
            (e.cwd / PATH).write_text("## Decision\nnext commit\n")
            commit(e.cwd)
            return data

        with patch.object(file_view, "read_snapshot", advance):
            result = (await client.get("/api/project-files/demo", params=params)).json()
            assert result["status"] == "STALE" and "content" not in result


@host
@run
async def test_publications_across_multiple_renames(e):
    from worker import profiles

    watch = e.register(e.cwd, watch=True)
    profiles.change(
        e, watch, f'schema_version=1\nproject_id="{watch}"\npriority=2', 0, commit=True
    )
    e.register(e.cwd, "demo")
    put(e, text="priority=3", version=1)
    e.cfg.allowed_projects["renamed"] = e.cfg.allowed_projects.pop("demo")
    e.register(e.cwd, "renamed")
    result = await ex.async_snapshot(e, "renamed", replay={})
    assert result["profile_version"] == 2
    selected = [r for r in result["timeline"] if r["event"] == "PROFILE_UPDATED"][-1]
    cursor = lab_replay.resume(selected["event_cursor"], None)
    past = await ex.async_snapshot(e, "renamed", before=cursor["before"], replay=cursor)
    assert past["profile_version"] == 1
    assert all("replay" not in row["sanitized_payload"] for row in e.events())


def test_sparse_profile_lookup_does_not_walk_whole_history(e):
    import time

    put(e, text="priority=1")
    e.cfg.allowed_projects["renamed"] = e.cfg.allowed_projects.pop("demo")
    e.register(e.cwd, "renamed")
    now = time.time()
    with e.transaction():
        e.db.executemany(
            """INSERT INTO events(project_id,event_type,source,timestamp,sanitized_payload)
                            VALUES('renamed',?,'worker',?,'{}')""",
            (
                ("PROJECT_RENAMED" if i % 10 == 0 else "TOOL_STARTED", now)
                for i in range(20000)
            ),
        )
    # A full scan of either the events table or the name history exceeds this
    # instruction budget. Keep it independent of the test host's wall clock.
    e.db.set_progress_handler(lambda: 1, 5000)
    try:
        version, profile, _ = ex.profile_at(e, "renamed", now, {})
        assert version == 1 and profile.priority == 1
    finally:
        e.db.set_progress_handler(None, 0)


@host
@run
async def test_identical_git_objects_are_read_once_and_keep_both_paths(e):
    from worker import git_safe

    names = ["adr/a.md", "adr/b.md"]
    (e.cwd / "adr").mkdir()
    for name in names:
        (e.cwd / name).write_text("## Decision\nIdentical content\n")
    commit(e.cwd)
    rev = trees.head(e.cwd)
    put(e, text=f'knowledge={json.dumps(names)}\nverified_revision="{rev}"')
    inputs = []
    command = git_safe.Git.git

    def track(self, *args, **kw):
        if args[0] == "cat-file":
            inputs.extend(kw["data"].splitlines())
        return command(self, *args, **kw)

    with patch.object(git_safe.Git, "git", track):
        result = await read(e)
    assert [r["path"] for r in result["decisions"]] == names
    assert inputs == [result["decisions"][0]["digest"].encode()]
    assert all(r["preview"] for r in result["decisions"])


@host
@run
async def test_legacy_registration_only_reconstructs_known_alias(e):
    from worker import profiles

    watch = e.register(e.cwd, watch=True)
    profiles.change(
        e, watch, f'schema_version=1\nproject_id="{watch}"\npriority=2', 0, commit=True
    )
    e.register(e.cwd, "demo")
    # Simulate the ledger predating the introduction of rename provenance.
    e.db.execute("DELETE FROM events WHERE event_type='PROJECT_RENAMED'")
    assert (await read(e))["profile_version"] == 1
    e.db.execute("DELETE FROM events WHERE event_type='PROJECT_REGISTERED'")
    assert (await read(e))["profile_version"] == 0
