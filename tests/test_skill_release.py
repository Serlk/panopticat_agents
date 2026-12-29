"""One reviewed description, disposable trust directory, no live agent calls."""

import json
from unittest.mock import patch

import pytest

from worker import context, lab_backup, profiles, routing, semantic
from worker import lab_registry as reg
from worker import skill_release as release
from worker import skill_review as review
from worker.engine import Job

from .test_providers import Fake, configure
from .test_skill_followup import baseline, client, observe, setup
from .test_skill_review import NEW, authority, sign
from .test_static_read import delegate
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def snapshot(e, category="testing"):
    return routing.snapshot(
        e,
        Job(
            project="demo",
            task="Read the two inputs",
            criteria=["Report evidence"],
            kind="analyze",
            category=category,
            required_skills=["physics"],
        ),
    )


async def reviewed(e, c, key):
    _, done = await baseline(e, c)
    args = e, "demo", done["receipt"], NEW
    raw = review.handoff(*args)
    with pytest.raises(ValueError):
        release.activate(e, "demo", raw, reg.sha(raw))
    review.handoff(*args, signed=sign(key, raw))
    return done, raw


@host
@run
async def test_activation_scoped_frozen_same_exact_bytes_and_rollback(e):
    paths = setup(e)
    before = paths["physics"].read_bytes()
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            done, raw = await reviewed(e, c, key)
            p = profiles.stored(e, "demo")[1]
            old = snapshot(e)
            assert "skill_versions" not in old
            assert "release" not in await observe(c, done)
            obj = release.activate(e, "demo", raw, reg.sha(raw))
            assert release.activate(e, "demo", raw, reg.sha(raw)) == obj
            assert (await observe(c, done))["release"] == {
                "status": "ACTIVE",
                "version": 1,
            }
            assert paths["physics"].read_bytes() == before
            current = snapshot(e)
            assert current["skill_versions"] == {"codex": obj["digest"]}
            assert "skill_versions" not in snapshot(e, "source_analysis")
            assert current["selected"] == old["selected"]
            assert context.frozen_text(e, p, old, "codex")["physics"] == before.decode()
            assert (
                context.frozen_text(e, p, current, "kimi")["physics"] == before.decode()
            )
            assert context.matches_selection(e, p, old, "codex")
            assert context.matches_selection(e, p, current, "codex")
            expected = before.replace(b"read fixture", NEW.encode()).decode()
            assert context.frozen_text(e, p, current, "codex")["physics"] == expected
            assert (
                current["codex_selected"]["physics"]
                == json.loads(raw)["candidate_sha256"]
            )
            req = semantic.Inspect(
                action="skills", category="testing", query="traction"
            )
            report = await semantic.inspect(e, "demo", req)
            assert report["mode"] == "TEXT"
            assert report["skill_release"] == {"version": 1, "evaluated_k": 1}
            assert report["recommendations"][0]["name"] == "physics"
            assert "skill_release" not in await semantic.inspect(
                e, "demo", req.model_copy(update={"agent": "kimi"})
            )
            seen = []

            async def work(cfg, folder, prompt, sid, cmd):
                with pytest.raises(ValueError, match="drain"):
                    release.rollback(e, "demo", "codex", "testing", obj["digest"])
                for name in ("physics", "verify"):
                    seen.append(await cmd({"tool": "read_skill", "name": name}))
                for path in ("app.py", "test_app.py"):
                    await cmd({"tool": "read_file", "path": path})
                return None, {"summary": "inspected"}, 32

            configure(e, Fake("codex", work))
            t = await delegate(
                e, required_skills=["physics"], category="testing", provider="codex"
            )
            assert t["status"] == "COMPLETED", t.get("reason")
            assert seen[0]["text"] == expected
            assert (await observe(c, done))["arms"]["description"]["read"] == 1
            for _ in range(2):
                assert (
                    release.rollback(e, "demo", "codex", "testing", obj["digest"])[
                        "status"
                    ]
                    == "ROLLED_BACK"
                )
            with pytest.raises(ValueError, match="skill version changed"):
                e.save(t | {"status": "QUEUED"})
            assert e.task(t["task_id"])["status"] == "COMPLETED"
            assert not context.matches_selection(e, p, current, "codex")
            assert snapshot(e)["codex_selected"] == old["codex_selected"]
            with pytest.raises(ValueError):
                context.frozen_text(e, p, current, "codex")
            with pytest.raises(ValueError):
                release.activate(e, "demo", raw, reg.sha(raw))
            assert paths["physics"].read_bytes() == before


@host
@run
async def test_invalid_activation_atomic_revoke_and_fail_closed(e):
    paths = setup(e)
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            done, raw = await reviewed(e, c, key)
            bad = reg.encode(json.loads(raw) | {"after": "another"})
            for packet, confirm in ((raw, "0" * 64), (bad, reg.sha(bad))):
                with pytest.raises(ValueError):
                    release.activate(e, "demo", packet, confirm)
            with (
                patch.object(reg, "event", side_effect=RuntimeError),
                pytest.raises(RuntimeError),
            ):
                release.activate(e, "demo", raw, reg.sha(raw))
            assert release.status(e, "demo", "codex", "testing") == {
                "status": "ORIGINAL"
            }
            obj = release.activate(e, "demo", raw, reg.sha(raw))
            assert NEW not in json.dumps(obj, ensure_ascii=False)
            assert lab_backup.verify(e) == 6
            p = profiles.stored(e, "demo")[1]
            current = snapshot(e)
            for path in (paths["physics"], pub):
                orig = path.read_bytes()
                path.write_bytes(orig + b"x")
                assert not context.matches_selection(e, p, current, "codex")
                assert "skill_versions" not in snapshot(e)
                path.write_bytes(orig)
            assert context.matches_selection(e, p, current, "codex")
            directory = release.private_root(e)
            (blob,) = directory.rglob(obj["address"])
            blob.write_bytes(b"[]")
            assert "skill_versions" not in snapshot(e)
            assert (await observe(c, done))["release"]["status"] == "UNVERIFIED"
            with pytest.raises(ValueError):
                release.rollback(e, "demo", "codex", "testing", "0" * 64)
            release.rollback(e, "demo", "codex", "testing", obj["digest"])
            assert (await observe(c, done))["release"]["status"] == "ROLLED_BACK"


@host
@run
async def test_kimi_isolated_carrier_control_project_and_revision(e):
    from pathlib import Path

    from worker import runtime
    from worker.server import build

    from . import test_skill_shadow
    from .test_file_view import commit
    from .test_profiles import add, put
    from .test_system import job

    paths = setup(e)
    add(e, "other")
    put(e, "other")
    pub, key = authority(e)
    sample = test_skill_shadow.sample

    def kimi_sample(e):
        return sample(e) | {"agent": "kimi"}

    with (
        patch.object(review, "PUBLIC", pub.parent),
        patch.object(test_skill_shadow, "sample", kimi_sample),
    ):
        async with client(e) as c:
            _, raw = await reviewed(e, c, key)
            obj = release.activate(e, "demo", raw, reg.sha(raw))
            assert release.status(e, "other", "kimi", "testing") == {
                "status": "ORIGINAL"
            }
            with pytest.raises(ValueError):
                release.activate(e, "other", raw, reg.sha(raw))
            assert release.status(e, "demo", "codex", "testing") == {
                "status": "ORIGINAL"
            }
            expected = (
                paths["physics"].read_bytes().replace(b"read fixture", NEW.encode())
            )
            data = (
                await build(e).call_tool(
                    "project_skills",
                    {
                        "action": "resolve",
                        "agent": "kimi",
                        "category": "testing",
                        "name": "physics",
                    },
                )
            )[1]
            assert data["instructions"] == expected.decode()
            with patch.object(e, "start"):
                i = e.submit(job(category="testing", required_skills=["physics"]))[
                    "task_id"
                ]
            task = e.task(i)
            assert task["profile"]["skill_versions"] == {"kimi": obj["digest"]}
            ctx = runtime.job_context.set((e, i))
            try:
                with (
                    patch.object(runtime, "managed", return_value=""),
                    patch.object(runtime, "KHOME", e.root / "fake"),
                ):
                    args = runtime.carrier(e.cfg, e.folder(i), e.root / "sock", None)
                    k = args.index("/skills/physics/SKILL.md")
                    assert (
                        args[k - 2] == "--ro-bind"
                        and Path(args[k - 1]).read_bytes() == expected
                    )
                    assert (
                        str(paths["physics"]) not in args
                        and "/skills/client-only/SKILL.md" not in args
                    )
            finally:
                runtime.job_context.reset(ctx)
            (e.cwd / "new").write_text("revision")
            commit(e.cwd)
            assert (
                release.status(e, "demo", "kimi", "testing")["status"] == "UNVERIFIED"
            )
            assert not context.matches_selection(
                e, profiles.stored(e, "demo")[1], task["profile"], "kimi"
            )


@host
@run
async def test_restore_cannot_activate_or_read_the_separate_overlay(e):
    from worker.engine import Engine

    setup(e)
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            _, raw = await reviewed(e, c, key)
            release.activate(e, "demo", raw, reg.sha(raw))
            restored = Engine(
                e.cfg.model_copy(
                    update={"workspace_root": str(e.root.parent / "restored")}
                ),
                e.cwd,
            )
            try:
                e.db.backup(restored.db)
                assert lab_backup.verify(e, restored.root) == 6
                assert not (restored.root / "skill-versions").exists()
                lab_backup.restrict_restored(e, restored)
                assert (
                    release.status(restored, "demo", "codex", "testing")["status"]
                    == "HISTORICAL"
                )
                with pytest.raises(ValueError):
                    release.activate(restored, "demo", raw, reg.sha(raw))
            finally:
                restored.db.close()


@host
@run
async def test_cli_separate_owner_action_and_disconnected_input(e):
    import io
    import sys
    from contextlib import redirect_stderr, redirect_stdout

    from worker import policy
    from worker.engine import Engine

    setup(e)
    pub, key = authority(e)
    with patch.object(review, "PUBLIC", pub.parent):
        async with client(e) as c:
            _, raw = await reviewed(e, c, key)
            packet = e.root.parent / "test-packet.json"
            packet.write_bytes(raw)

            def run_cli(*args, answer=None):
                out = io.StringIO()
                # Unit-test the command parser against a second connection to the
                # disposable fixture only. Never invoke an installed executable.
                with (
                    patch.object(sys, "argv", ["test", *args]),
                    patch.object(sys, "stdin", io.StringIO()) as stdin,
                    patch("builtins.input", return_value=answer) as prompt,
                    patch.object(review, "load", return_value=e.cfg),
                    patch.object(policy, "load", return_value=e.cfg),
                    patch(
                        "worker.engine.Engine",
                        side_effect=lambda cfg, existing: Engine(
                            cfg, e.cwd, existing=existing
                        ),
                    ),
                    redirect_stdout(out),
                    redirect_stderr(io.StringIO()),
                ):
                    stdin.isatty = lambda: answer is not None
                    review.main()
                    assert prompt.call_count == int(answer is not None)
                    return json.loads(out.getvalue())

            for answer in (None, "incorrect"):
                with pytest.raises(SystemExit):
                    run_cli("activate", "demo", str(packet), answer=answer)
            slot = "demo", "codex", "testing"
            assert run_cli("status", *slot) == {"status": "ORIGINAL"}
            approval = run_cli("activate", "demo", str(packet), answer=reg.sha(raw))
            assert approval["status"] == "ACTIVE"
            assert run_cli("status", *slot)["status"] == "ACTIVE"
            with pytest.raises(SystemExit):
                run_cli("rollback", *slot)
            assert (
                run_cli("rollback", *slot, answer=approval["digest"])["status"]
                == "ROLLED_BACK"
            )


@host
@run
async def test_second_writer_retires_version_before_submission_and_during_lookup(e):
    from worker import local_order, memory
    from worker.engine import Engine

    from .test_system import job
    from .vector_browser import embedding

    setup(e)
    pub, key = authority(e)
    with (
        patch.object(review, "PUBLIC", pub.parent),
        patch.object(local_order, "enabled", return_value=True),
        patch.object(local_order, "present", return_value=False),
    ):
        async with client(e) as c:
            _, raw = await reviewed(e, c, key)
            obj = release.activate(e, "demo", raw, reg.sha(raw))
            frozen = snapshot(e)
            assert frozen["skill_versions"] == {"codex": obj["digest"]}
            req = semantic.Inspect(
                action="skills", category="testing", query="traction"
            )

            async def embed(e, pid, pin, rev, query, docs, **kwargs):
                assert NEW not in str(docs)
                return [embedding(1, 0)] * (len(docs) + 1), False

            with (
                patch.object(local_order, "present", return_value=True),
                patch.object(memory, "cached_embed", side_effect=embed),
            ):
                hybrid = await semantic.inspect(e, "demo", req)
                assert hybrid["mode"] == "NPU" and "skill_release" not in hybrid
                assert len(hybrid["recommendations"]) > 1
            other = Engine(e.cfg, e.cwd, existing=True)

            async def concurrent(e, pid, pin, rev, query, docs, **kwargs):
                release.rollback(other, "demo", "codex", "testing", obj["digest"])
                return [embedding(1, 0)] * (len(docs) + 1), False

            try:
                with (
                    patch.object(local_order, "present", return_value=True),
                    patch.object(memory, "cached_embed", side_effect=concurrent),
                    pytest.raises(ValueError, match="candidates changed"),
                ):
                    await semantic.inspect(
                        e,
                        "demo",
                        semantic.Inspect(
                            action="skills", category="testing", query="traction"
                        ),
                    )
                assert (
                    release.status(e, "demo", "codex", "testing")["status"]
                    == "ROLLED_BACK"
                )
                with (
                    patch.object(routing, "snapshot", return_value=frozen),
                    patch.object(e, "start") as launch,
                    pytest.raises(ValueError, match="skill version changed"),
                ):
                    e.submit(job(category="testing", required_skills=["physics"]))
                assert not e.all() and not launch.called
            finally:
                other.db.close()
