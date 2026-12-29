"""Operator comparisons from disposable, committed Markdown under one project."""

import json
from unittest.mock import patch

from worker import center, git_safe, lab_replay

from .test_decision_history import read, save
from .test_monitor_history import paired
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run

FIRST = "# First\n## Context\noriginal prose\n## Decision\nstable\n## Alternatives\nprivate example\n"
SECOND = "# Second\n## Context\nreplacement prose\n## Decision\nstable\n## Consequences\nother\n"
URL = "/api/lab/demo/decision-comparison"


async def get(client, target, base=None):
    headers = {"X-Decision-Reference": target}
    if base is not None:
        headers["X-Decision-Baseline"] = base
    return await client.get(URL, headers=headers)


async def refs(e):
    view = await read(e)
    events = [row for row in view["timeline"] if row["event"] == "PROFILE_UPDATED"]
    return [
        (await read(e, event["event_cursor"]))["decisions"][0]["decision_cursor"]
        for event in reversed(events)
    ]


@host
@run
async def test_two_cuts_at_same_timestamp_recheck_and_keep_text_private(e):
    a = save(e, FIRST)
    b = save(e, SECOND, 1)
    e.db.execute("UPDATE profiles SET at=100 WHERE project='demo'")
    e.db.execute("UPDATE events SET timestamp=100 WHERE event_type='PROFILE_UPDATED'")
    prev, current = await refs(e)
    app = center.app_for(e)
    async with paired(e, app, "read") as viewer:
        assert (await get(viewer, current, prev)).status_code == 403
    async with paired(e, app, "control") as c:
        git = git_safe.Git.git
        batches = []

        def track(self, *args, **kw):
            if args[0] == "cat-file":
                batches.append(kw["data"].splitlines())
            return git(self, *args, **kw)

        with patch.object(git_safe.Git, "git", track):
            result = await get(c, current)
        assert (
            result.status_code == 200 and result.headers["cache-control"] == "no-store"
        )
        assert len(batches) == 1 and len(batches[0]) == 2
        data = result.json()
        assert data == (await get(c, current, prev)).json()
        assert data["before"] == {"version": 1, "revision": a}
        assert data["after"] == {"version": 2, "revision": b}
        assert not data["identical"] and not data["limited"]
        rows = {r["kind"]: r for r in data["sections"]}
        assert rows["context"] == {
            "kind": "context",
            "before": [[2, 3]],
            "after": [[2, 3]],
            "change": "CHANGED",
        }
        assert rows["decision"]["change"] == "UNCHANGED"
        assert rows["alternatives"]["change"] == "REMOVED"
        assert rows["consequences"]["change"] == "ADDED"
        for private in (
            "prose",
            "stable",
            "private",
            "First",
            "Second",
            "digest",
            "docs/",
            current,
            prev,
        ):
            assert private not in result.text
        assert (await get(c, current, current)).status_code == 409
        assert (await get(c, prev)).status_code == 409
        assert (await get(c, current, "bad")).status_code == 409
        assert (await get(c, (await read(e))["page_cursor"])).status_code == 409
        assert (await get(c, current, prev)).status_code == 200
        assert "decisions" not in json.dumps(e.events())


@host
@run
async def test_compare_nonadjacent_and_shifted_lines(e):
    save(e, FIRST)
    save(e, SECOND, 1)
    save(e, FIRST.replace("original prose", "first\nsecond"), 2)
    a, _, c = await refs(e)
    async with paired(e, center.app_for(e), "control") as client:
        data = (await get(client, c, a)).json()
        assert data["before"]["version"] == 1 and data["after"]["version"] == 3
        assert data == (await get(client, a, c)).json()
        assert (await get(client, c)).json()["before"]["version"] == 2
        moved = next(r for r in data["sections"] if r["kind"] == "decision")
        assert moved == {
            "kind": "decision",
            "before": [[4, 5]],
            "after": [[5, 6]],
            "change": "UNCHANGED",
        }


def test_duplicate_sections_and_limits_never_infer_equality():
    from worker.decision_history import MAX_SECTIONS, compare_sections

    repeated = "# doc\n## Context\none\n## Контекст\ntwo\n"
    data = compare_sections(repeated, repeated)
    assert data["identical"] and data["sections"] == [
        {
            "kind": "context",
            "before": [[2, 3], [4, 5]],
            "after": [[2, 3], [4, 5]],
            "change": "AMBIGUOUS",
        }
    ]
    assert compare_sections("", repeated)["sections"][0]["change"] == "AMBIGUOUS"
    limited = compare_sections("## Context\n" * (MAX_SECTIONS + 1), SECOND)
    assert limited["limited"] and not limited["sections"]
    assert (
        compare_sections("## Context\na\r\n", "## Context\na\n")["sections"][0][
            "change"
        ]
        == "CHANGED"
    )


@host
@run
async def test_two_project_refs_and_other_paths_rejected_before_blob_read(e):
    from worker import decision_history, trees
    from worker import experience as ex

    from .test_decision_history import PATH
    from .test_file_view import commit
    from .test_profiles import add, put

    add(e, "other")
    e.daemon = True
    for pid in ("demo", "other"):
        root = e.cfg.allowed_projects[pid].root
        (root / PATH).parent.mkdir(parents=True, exist_ok=True)
        for i, body in enumerate([FIRST, SECOND]):
            for name in (PATH, "adr.md", "docs/adr/other.md"):
                (root / name).write_text(body)
            commit(root)
            put(
                e,
                pid,
                text=f'knowledge=["{PATH}","docs/adr/other.md"]\nverified_revision="{trees.head(root)}"',
                version=i,
            )
    prev, now = await refs(e)
    other = (await ex.async_snapshot(e, "other", replay={}))["decisions"][0][
        "decision_cursor"
    ]
    wrong = (await read(e))["decisions"][1]["decision_cursor"]
    async with paired(e, center.app_for(e), "control") as c:
        with patch.object(decision_history, "compare_git") as call:
            for a, b in [(other, prev), (now, other), (wrong, prev)]:
                assert (await get(c, a, b)).status_code == 409
            e.cfg.allowed_projects["demo"].exclude = [PATH]
            assert (await get(c, now, prev)).status_code == 409
            call.assert_not_called()


@host
@run
async def test_current_profile_revoked_during_read(e):
    from worker import decision_history, monitor_history

    from .test_profiles import put

    save(e, FIRST)
    save(e, SECOND, 1)
    prev, now = await refs(e)
    offload = monitor_history.offload

    async def revoke(fn, *args):
        data = await offload(fn, *args)
        if fn == decision_history.compare_git:
            put(e, text="knowledge=[]", version=2)
        return data

    async with paired(e, center.app_for(e), "control") as c:
        with patch.object(monitor_history, "offload", revoke):
            result = await get(c, now, prev)
            assert result.status_code == 409 and "Context" not in result.text
        assert e.experience_readers == 0 and (await get(c, now)).status_code == 409


@host
@run
async def test_comparison_respects_publication_gaps_and_expiry(e):
    import time

    from worker import decision_history, trees

    from .test_decision_history import PATH
    from .test_profiles import put

    save(e, FIRST)
    put(e, text=f'knowledge=["{PATH}"]', version=1)
    save(e, SECOND, 2)
    last = (await read(e))["decisions"][0]["decision_cursor"]
    async with paired(e, center.app_for(e), "control") as c:
        assert (await get(c, last)).status_code == 409
        with patch.object(decision_history, "compare_git") as call:
            import pytest

            from worker import decision_compare

            with (
                patch("time.time", return_value=time.time() + 1805),
                pytest.raises(ValueError),
            ):
                await decision_compare.read(e, "demo", last)
            call.assert_not_called()
        assert trees.head(e.cwd) == (await read(e))["current_revision"]


@host
@run
async def test_cancellation_keeps_shared_lease_until_git_finishes(e):
    import asyncio
    import threading

    import pytest

    from worker import decision_compare, decision_history

    save(e, FIRST)
    save(e, SECOND, 1)
    _, now = await refs(e)
    started, release = threading.Event(), threading.Event()

    def blocked(*args):
        started.set()
        assert release.wait(5)
        return {}

    e.experience_readers = 1
    with patch.object(decision_history, "compare_git", blocked):
        task = asyncio.create_task(decision_compare.read(e, "demo", now))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done() and e.experience_readers == 2
            with pytest.raises(ValueError, match="history busy"):
                await read(e)
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert e.experience_readers == 1


@host
@run
async def test_profile_only_change_compares_one_immutable_blob(e):
    from .test_decision_history import PATH
    from .test_profiles import put

    rev = save(e, FIRST)
    put(
        e,
        text=f'knowledge=["{PATH}"]\nverified_revision="{rev}"\npriority=3',
        version=1,
    )
    target = (await read(e))["decisions"][0]["decision_cursor"]
    original = git_safe.Git.git
    inputs = []

    def track(self, *args, **kw):
        if args[0] == "cat-file":
            inputs.extend(kw["data"].splitlines())
        return original(self, *args, **kw)

    async with paired(e, center.app_for(e), "control") as c:
        with patch.object(git_safe.Git, "git", track):
            result = (await get(c, target)).json()
        assert result["identical"] and len(inputs) == 1
        assert all(r["change"] == "UNCHANGED" for r in result["sections"])
        assert (
            await c.get(URL, headers=[("x-decision-reference", target)] * 2)
        ).status_code == 409
        assert (await c.get(URL)).status_code == 409
        with patch(
            "worker.lab_replay._CURSOR",
            lab_replay.Fernet(lab_replay.Fernet.generate_key()),
        ):
            assert (await get(c, target)).status_code == 409


@host
@run
async def test_invalid_prior_tree_never_substitutes_current_head(e):
    from .test_decision_history import PATH

    old = save(e, FIRST)
    save(e, SECOND, 1)
    current = (await read(e))["decisions"][0]["decision_cursor"]
    original = git_safe.Git.git
    fake = "a" * 40
    async with paired(e, center.app_for(e), "control") as c:
        for mode, kind, length in (
            ("120000", "blob", 5),
            ("100644", "blob", 65537),
            ("040000", "tree", 10),
        ):
            invoked = []

            def changed(
                self, *args, mode=mode, kind=kind, length=length, invoked=invoked, **kw
            ):
                if "ls-tree" in args and old in args:
                    invoked.append(old)
                    return f"{mode} {kind} {fake} {length}\t{PATH}\0".encode()
                if "cat-file" in args:
                    raise AssertionError("must fail before reading blobs")
                return original(self, *args, **kw)

            with patch.object(git_safe.Git, "git", changed):
                response = await get(c, current)
                assert (
                    response.status_code == 409
                    and invoked == [old]
                    and PATH not in response.text
                )


@host
@run
async def test_hidden_input_and_disconnected_session(e):
    from worker import decision_history, monitor_history

    save(e, FIRST)
    save(e, SECOND, 1)
    past, now = await refs(e)
    async with paired(e, center.app_for(e), "control") as c:
        original = decision_history.file_view.text_preview

        def private(blob, revision):
            if b"original prose" in blob:
                return {"status": "UNAVAILABLE"}
            return original(blob, revision)

        with patch.object(decision_history.file_view, "text_preview", private):
            assert (await get(c, now, past)).status_code == 409
        offload = monitor_history.offload

        async def disconnect(fn, *args):
            result = await offload(fn, *args)
            if fn == decision_history.compare_git:
                # Close the same local operator session before delivery.
                response = await c.post("/api/control", json={"action": "logout"})
                assert response.status_code == 200
            return result

        with patch.object(monitor_history, "offload", disconnect):
            r = await get(c, now, past)
            assert r.status_code == 401 and "CHANGED" not in r.text


@host
@run
async def test_backdated_publication_after_cut_never_replaces_baseline(e):
    first = save(e, FIRST)
    last = save(e, SECOND, 1)
    target = (await read(e))["decisions"][0]["decision_cursor"]
    # A late observation between the two publications must not enter this page.
    at = e.db.execute(
        "SELECT timestamp FROM events WHERE event_type='PROFILE_UPDATED' ORDER BY event_id LIMIT 1"
    ).fetchone()[0]
    e.emit(
        "PROFILE_UPDATED",
        project="demo",
        source="codex",
        at=at,
        payload={"version": 1, "digest": "bad"},
    )
    async with paired(e, center.app_for(e), "control") as c:
        comparison = (await get(c, target)).json()
        assert (
            comparison["before"]["revision"] == first
            and comparison["after"]["revision"] == last
        )
        refreshed = (await read(e))["decisions"][0]["decision_cursor"]
        assert (await get(c, refreshed)).status_code == 409
