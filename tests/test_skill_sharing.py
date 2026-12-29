"""Owner actions and recovery on disposable catalogs, without network or models."""

import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from worker import context, lab_backup, profiles
from worker import lab_registry as reg
from worker import skill_duplicates as dup
from worker import skill_share as share
from worker.engine import Engine

from .test_profiles import add, put
from .test_skill_library import skill
from .test_system import e as e  # noqa: PLC0414
from .test_system import host


def test_restore_never_resurrects_consent_or_refunds_spent_budget(e):
    other = Engine(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "other")}), e.cwd
    )
    try:
        dup.configure(e, True)
        e.providers.save(
            dup.STATE, state="READY", pairs=[{"method": "NPU"}], next_at=100
        )
        one = "skill-pair/" + "a" * 64
        two = "skill-pair/" + "b" * 64
        e.providers.save(one, task="old", generation=1)
        e.db.backup(other.db)
        dup.configure(e, False)
        now = time.time()
        e.providers.save(dup.STATE, last_review=now, next_at=now + dup.DAY)
        e.providers.save(two, task="new", generation=2)
        lab_backup.restrict_restored(e, other)
        data = other.providers.read(dup.STATE)
        assert not data["enabled"] and data["state"] == "OFF"
        assert data["last_review"] == now and data["next_at"] == now + dup.DAY
        assert data["generation"] > 2 and not data.get("pairs")
        assert other.providers.read(one) and other.providers.read(two)
        dup.configure(other, True)
        assert not dup.schedule(other, [])
        assert other.providers.read(dup.STATE)["last_review"] == now
    finally:
        other.db.close()


def arrange(e):
    e.daemon = True
    for pid in ("demo", "next", "third"):
        if pid != "demo":
            add(e, pid)
        skill(e, pid, "verify-build")
        put(
            e,
            pid=pid,
            text='[skills]\nshared=["verify-build"]\n[routing.testing]\nrequired_skills=["verify-build"]',
        )
    return share.preview(e, "shared", "verify-build", ["demo", "next"])


def path(e, pid):
    return e.root / "profile-skills/projects" / pid / "shared/verify-build"


def common(e):
    return e.root / "profile-skills/common/shared/verify-build/SKILL.md"


def verify(e, pid, origin):
    p = profiles.stored(e, pid)[1]
    index = context.catalog(e, p)
    assert index.entries["verify-build"].origin == origin
    f = context.catalog_path(e, p, "shared", "verify-build")
    assert (f == common(e)) == (origin == "common")
    for agent in ("kimi", "codex"):
        bundle = index.bundle("testing", ["verify-build"], agent)
        result = context.verified_text(e, p, bundle.hashes, agent, category="testing")
        assert "PRIVATE_BODY" in result["verify-build"]


@host
def test_true_directory_exchange_third_project_and_partial_withdrawal(e):
    a = arrange(e)
    assert not (e.root / "skill-transfers").exists()
    assert share.compare(e, "shared", "demo", a.name, "next", a.name) == []
    out = share.change(e, a, a.digest())
    assert out == {"demo": "common", "next": "common"}
    assert share.change(e, a, a.digest()) == out
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='SKILL_SHARED'"
        ).fetchone()[0]
        == 2
    )
    assert common(e).stat().st_nlink == 1
    assert not (path(e, "next") / "SKILL.md").exists()
    verify(e, "demo", "common")
    verify(e, "next", "common")
    verify(e, "third", "project")
    third = share.preview(e, "shared", a.name, ["third"])
    share.change(e, third, third.digest())
    verify(e, "third", "common")
    assert share.change(e, a, a.digest(), rollback=True, projects=["next"]) == {
        "next": "project"
    }
    verify(e, "next", "project")
    verify(e, "third", "common")
    verify(e, "demo", "common")
    assert share.status(e, a) == {"demo": "common", "next": "project"}
    assert all(
        "PRIVATE_BODY" not in row[0]
        for row in e.db.execute(
            "SELECT sanitized_payload FROM events WHERE event_type LIKE 'SKILL_SHARE%'"
        )
    )


@pytest.mark.parametrize("cut", [1, 2, 3, 4])
@host
def test_recover_after_publication_or_each_exchange(e, cut):
    plan = arrange(e)
    publish = share._publish
    count = 0

    def interrupt(*args, **kwargs):
        nonlocal count
        publish(*args, **kwargs)
        count += 1
        if count == cut:
            raise OSError("disk interrupted")

    with patch.object(share, "_publish", side_effect=interrupt), pytest.raises(OSError):
        share.change(e, plan, plan.digest())
    assert not e.db.in_transaction
    again = Engine(e.cfg, e.cwd, existing=True)
    again.daemon = True
    try:
        frozen = share.recover(again, plan.digest())
        assert frozen == plan
        states = share.status(again, frozen)
        assert len([x for x in states.values() if x == "common"]) == max(0, cut - 2)
        assert set(share.change(again, frozen, plan.digest()).values()) == {"common"}
        assert set(
            share.change(again, frozen, plan.digest(), rollback=True).values()
        ) == {"project"}
        verify(again, "demo", "project")
        verify(again, "next", "project")
    finally:
        again.db.close()


@host
def test_denies_consent_mismatch_busy_changed_profile_and_active_release(e):
    plan = arrange(e)
    with pytest.raises(ValueError):
        share.change(e, plan, "0" * 64)
    with e.lock("orchestrator"), pytest.raises(ValueError, match="busy"):
        share.change(e, plan, plan.digest())
    e.db.execute(
        "INSERT INTO lab_objects VALUES(?,?,?,?,?,?)",
        (
            reg.scope(e, "next"),
            "skill_release",
            "release",
            1,
            "a" * 64,
            '{"status":"ACTIVE"}',
        ),
    )
    with pytest.raises(ValueError, match="active description"):
        share.change(e, plan, plan.digest())
    e.db.execute("DELETE FROM lab_objects WHERE kind='skill_release'")
    put(e, pid="next", version=1, text='[skills]\nshared=["verify-build"]')
    with pytest.raises(ValueError, match="preview changed"):
        share.change(e, plan, plan.digest())
    assert not (e.root / "skill-transfers").exists() and not common(e).exists()


@host
def test_different_instructions_only_allow_review_and_no_foreign_pin(e):
    plan = arrange(e)
    f = path(e, "next") / "SKILL.md"
    raw = f.read_bytes()
    f.write_bytes(raw + b"DISAGREEMENT\n")
    assert any(
        "DISAGREEMENT" in x
        for x in share.compare(e, "shared", "demo", plan.name, "next", plan.name)
    )
    with pytest.raises(ValueError, match="different instructions"):
        share.change(e, plan, plan.digest())
    f.write_bytes(raw)
    foreign = path(e, "third") / "COMMON.sha256"
    foreign.write_text(plan.sha256)
    with pytest.raises(ValueError, match="unresolved pin"):
        share.change(e, plan, plan.digest())
    assert not common(e).exists()


@host
def test_rollback_after_common_loss_never_clobbers_modified_backups(e):
    plan = arrange(e)
    share.change(e, plan, plan.digest())
    common(e).unlink()
    assert share.status(e, plan) == {"demo": "unavailable", "next": "unavailable"}
    hold = share._pair(e, plan, "next")[1] / "SKILL.md"
    hold.write_bytes(b"unexpected change")
    with pytest.raises(ValueError, match="transfer state changed"):
        share.change(e, plan, plan.digest(), rollback=True)
    assert (path(e, "demo") / "COMMON.sha256").exists()
    share.change(e, plan, plan.digest(), projects=["demo"], rollback=True)
    verify(e, "demo", "project")
    assert hold.read_bytes() == b"unexpected change"


@host
def test_no_extra_files_symlink_or_hardlink(e):
    plan = arrange(e)
    link = path(e, "demo") / "additional"
    link.write_text("owner notes")
    with pytest.raises(ValueError, match="expected single file"):
        share.change(e, plan, plan.digest())
    link.unlink()
    parent = path(e, "next").parent
    moved = parent.with_name("moved")
    parent.rename(moved)
    parent.symlink_to(moved)
    with pytest.raises((ValueError, OSError)):
        share.change(e, plan, plan.digest())
    parent.unlink()
    moved.rename(parent)
    (e.root / "copy").hardlink_to(path(e, "next") / "SKILL.md")
    with pytest.raises(ValueError):
        share.change(e, plan, plan.digest())
    assert not common(e).exists()


@host
def test_pending_work_or_unknown_status_blocks_all_projects(e):
    plan = arrange(e)
    for payload in (
        '{"status":"WAITING_FOR_PROVIDER"}',
        '{"status":"REVIEW_PENDING"}',
        "{}",
    ):
        e.db.execute("INSERT OR REPLACE INTO jobs VALUES('held','next',?)", (payload,))
        with pytest.raises(ValueError, match="drain"):
            share.change(e, plan, plan.digest())
    assert not common(e).exists()
    assert not (e.root / "skill-transfers").exists()


@host
def test_corrupt_journal_and_stale_grants_never_replay(e):
    plan = arrange(e)
    token = plan.digest()
    share.change(e, plan, token)
    e.cfg.allowed_projects["next"].exclude = ["changed"]
    with pytest.raises(ValueError, match="binding"):
        share.change(e, plan, token, rollback=True)
    assert (path(e, "demo") / "COMMON.sha256").exists()
    e.cfg.allowed_projects["next"].exclude = []
    file = e.root / "skill-transfers" / token / "plan.json"
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="transfer record"):
        share.change(e, plan, token, rollback=True)
    with pytest.raises(ValueError):
        share.recover(e, "../" + token)


@host
def test_unsupported_atomic_operation_does_not_replace_skills(e):
    plan = arrange(e)
    with (
        patch.object(share.ctypes, "CDLL", return_value=object()),
        pytest.raises(ValueError, match="renameat2"),
    ):
        share.change(e, plan, plan.digest())
    assert not common(e).exists()
    verify(e, "demo", "project")
    verify(e, "next", "project")


def test_no_owner_cli_from_pipe():
    with (
        patch.object(
            share.sys,
            "argv",
            ["entry.py", "apply", "shared", "verify-build", "demo", "next"],
        ),
        patch.object(share.sys.stdin, "isatty", return_value=False),
        patch.object(share, "load") as settings,
        pytest.raises(SystemExit) as exc,
    ):
        share.main()
    assert exc.value.code == 2 and not settings.called


@host
@pytest.mark.parametrize("target", ["journal", "common", "exchange"])
def test_failed_fsync_must_be_retried_on_resume(e, target):
    plan = arrange(e)
    journal = e.root / "skill-transfers" / plan.digest()
    watched = {
        "journal": journal.parent,
        "common": common(e).parent.parent,
        "exchange": path(e, "demo").parent,
    }[target]
    published = {
        "journal": journal,
        "common": common(e),
        "exchange": path(e, "demo") / "COMMON.sha256",
    }[target]
    original = os.fsync

    def unreliable(fd):
        if published.exists() and os.path.samestat(os.fstat(fd), watched.stat()):
            raise OSError("flush failure")
        return original(fd)

    with patch.object(share.os, "fsync", side_effect=unreliable):
        for _ in range(2):
            with pytest.raises(OSError, match="flush failure"):
                share.change(e, plan, plan.digest())
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE event_type='SKILL_SHARED'"
    ).fetchone()
    share.change(e, share.recover(e, plan.digest()), plan.digest())
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='SKILL_SHARED'"
        ).fetchone()[0]
        == 2
    )


@host
def test_exit_mid_batch_then_resume_on_an_independent_connection(e):
    plan = arrange(e)
    child = """
import sys,os
sys.path.insert(0,sys.argv[1])
from worker import skill_share as share
from worker.policy import Settings
from worker.engine import Engine
e=Engine(Settings.model_validate_json(sys.stdin.read()),existing=True)
e.daemon=True
plan=share.preview(e,"shared","verify-build",["demo","next"])
publish=share._publish
def stop(*args,**kw):
    publish(*args,**kw)
    if kw.get("exchange"):
        os._exit(73)
share._publish=stop
share.change(e,plan,sys.argv[2])
"""
    result = subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            child,
            str(Path(share.__file__).resolve().parents[1]),
            plan.digest(),
        ],
        input=e.cfg.model_dump_json(),
        text=True,
        timeout=12,
        check=False,
    )
    assert result.returncode == 73
    assert share.status(e, plan) == {"demo": "common", "next": "project"}
    assert e.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not e.db.execute(
        "SELECT 1 FROM events WHERE event_type='SKILL_SHARED'"
    ).fetchone()
    assert share.change(e, share.recover(e, plan.digest()), plan.digest()) == {
        "demo": "common",
        "next": "common",
    }
    assert (
        e.db.execute(
            "SELECT count(*) FROM events WHERE event_type='SKILL_SHARED' AND json_extract(sanitized_payload,'$.reconciled')"
        ).fetchone()[0]
        == 1
    )
