import hashlib
import json
import os
from unittest.mock import patch

import pytest
from worker import admin, cloud
from worker import binding_audit as ba

from .test_supervision import inherit
from .test_system import e as e  # noqa: PLC0414


def previous(root):
    st = root.stat()
    dev = st.st_dev + 1
    marker = (root / ".git").stat()
    return {
        "root_id": f"{dev}:{st.st_ino}",
        "identity": hashlib.sha256(
            f"{root}:{dev}:{marker.st_ino}".encode()
        ).hexdigest()[:20],
    }


@pytest.fixture
def repo(e):
    with patch.object(cloud, "home", return_value=e.cwd.parent):
        pid = inherit(e)
        assert pid == "demo"
        yield e


def install(repo, pin):
    assert (
        repo.db.execute(
            "UPDATE provider_state SET body=? WHERE id='cloud-root/demo'",
            (json.dumps(pin),),
        ).rowcount
        == 1
    )


def test_read_only_and_private(repo):
    install(repo, previous(repo.cwd))
    before = list(map(tuple, repo.db.execute("SELECT * FROM provider_state")))
    with patch.object(ba, "witness", return_value="a" * 64):
        result = ba.audit(repo.cfg)
        assert result == {"schema": 1, "counts": {"DEVICE_CHANGED_UNPROVEN": 1}}
        private = ba.audit(repo.cfg, witnesses=True)
        assert list(private["witnesses"].values()) == [
            {"status": "DEVICE_CHANGED_UNPROVEN", "witness": "a" * 64}
        ]
        for secret in (
            "demo",
            str(repo.cwd),
            admin.identity(repo.cwd),
            previous(repo.cwd)["identity"],
        ):
            assert secret not in json.dumps(private)
    assert not cloud.policy(repo, "demo")
    assert before == list(map(tuple, repo.db.execute("SELECT * FROM provider_state")))


@pytest.mark.parametrize(
    "status",
    ["APPROVED", "QUEUED", "RUNNING", "UNKNOWN", "COMPLETED", "REVIEW_PENDING"],
)
def test_open_work(repo, status):
    install(repo, previous(repo.cwd))
    repo.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)",
        ("x", "demo", json.dumps({"status": status, "kind": "task"})),
    )
    with patch.object(ba, "witness", return_value="abc"):
        assert ba.audit(repo.cfg)["counts"] == {"DEVICE_CHANGED_PENDING": 1}


@pytest.mark.parametrize("old", [False, True])
def test_revoked(repo, old):
    pin = previous(repo.cwd)
    install(repo, pin)
    denied = pin["identity"] if old else admin.identity(repo.cwd)
    (repo.root / ("deny-" + denied)).symlink_to(repo.root / "absent")
    assert ba.audit(repo.cfg)["counts"] == {"DENIED": 1}


def test_missing_metadata_and_symlink(repo):
    install(repo, previous(repo.cwd))
    (repo.cwd / ".git").rename(repo.cwd / "original")
    assert ba.audit(repo.cfg)["counts"] == {"UNSAFE_OR_UNAVAILABLE": 1}
    (repo.cwd / ".git").symlink_to("original")
    assert ba.audit(repo.cfg)["counts"] == {"UNSAFE_OR_UNAVAILABLE": 1}


def test_unavailable_filesystem_and_unsafe_input(repo):
    with patch.object(ba, "_btrfs", side_effect=OSError):
        assert ba.audit(repo.cfg)["counts"] == {"CURRENT_NO_WITNESS": 1}
        pin = previous(repo.cwd)
        install(repo, pin)
        assert ba.audit(repo.cfg)["counts"] == {"UNVERIFIED": 1}
        install(repo, pin | {"identity": "0" * 20})
        assert ba.audit(repo.cfg)["counts"] == {"IDENTITY_MISMATCH": 1}
        install(repo, pin | {"identity": "../else"})
        assert ba.audit(repo.cfg)["counts"] == {"UNSAFE_OR_UNAVAILABLE": 1}
        install(repo, pin | {"linked": "unknown"})
        assert ba.audit(repo.cfg)["counts"] == {"LINKED": 1}


def test_pin_scope(repo):
    pin = cloud._root(repo, "demo")[1]
    with patch.object(
        ba,
        "_btrfs",
        side_effect=[(b"1", b"a"), (b"1", b"b")] * 2 + [(b"1", b"a"), (b"2", b"b")],
    ):
        original = ba.witness(repo.cwd, pin)
        assert len(original) == 64 and ba.witness(repo.cwd, pin) == original
        with pytest.raises(ValueError):
            ba.witness(repo.cwd, pin)
    repo.cfg.registered_cloud_providers = []
    assert ba.audit(repo.cfg)["counts"] == {"DISABLED": 1}
    repo.cfg.registered_cloud_providers = ["codex"]
    repo.db.execute("UPDATE registry SET archived=1 WHERE id='demo'")
    assert ba.audit(repo.cfg)["counts"] == {"ARCHIVED": 1}


def test_explicit_config(e):
    p = e.cfg.allowed_projects["demo"]
    p.identity = admin.identity(e.cwd)
    assert ba.audit(e.cfg)["counts"]["EXPLICIT_CURRENT"] == 1
    p.identity = "f" * 20
    assert ba.audit(e.cfg)["counts"]["EXPLICIT_MISMATCH"] == 1


def test_btrfs_on_disposable_checkout(repo):
    root = repo.cwd
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            ba._btrfs(fd)
        except (AttributeError, ValueError, OSError):
            pytest.skip("Btrfs witness unavailable")
    finally:
        os.close(fd)
    first = ba.audit(repo.cfg, witnesses=True)
    assert first["counts"] == {"CURRENT": 1}
    assert first == ba.audit(repo.cfg, witnesses=True)
    (root / "app.py").write_text("different content")
    assert first == ba.audit(repo.cfg, witnesses=True)
    (root / ".git").rename(root / "old")
    (root / ".git").mkdir()
    for d in ("objects", "refs"):
        (root / ".git" / d).mkdir()
    (root / ".git/HEAD").write_text("ref: refs/heads/main\n")
    assert ba.audit(repo.cfg)["counts"] == {"IDENTITY_MISMATCH": 1}


@pytest.mark.parametrize(
    ("body", "pending"),
    [
        ('{"status":"FAILED","result_revision":"partial"}', True),
        ('{"status":"FAILED","result_revision":null}', False),
        ('{"status":"PROPOSAL_ACCEPTED"}', False),
        ('{"status":"COMPLETED","kind":"research"}', False),
        ('{"status":"APPLIED"}', False),
        ("bad data", True),
        ("{}", True),
    ],
)
def test_retained_results(repo, body, pending):
    repo.db.execute("INSERT INTO jobs VALUES(?,?,?)", ("x", "demo", body))
    assert ba._review_pending(repo, "demo") is pending
    assert not ba._review_pending(repo, "foreign")


def test_lease_without_task_and_unit_after_failure(repo):
    repo.db.execute("""INSERT INTO remote_inference(node,attempt,project,phase,acquired,heartbeat)
        VALUES ('strata','test','demo','VERIFYING',1,1)""")
    assert ba._review_pending(repo, "demo")
    repo.db.execute("DELETE FROM remote_inference WHERE attempt='test'")
    repo.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)", ("x", "demo", '{"status":"FAILED"}')
    )
    assert not ba._review_pending(repo, "demo")
    repo.db.execute("INSERT INTO units VALUES('test','x',1)")
    assert ba._review_pending(repo, "demo")
    assert not ba._review_pending(repo, "foreign")


def test_explicit_private_witness(e):
    e.register(e.cwd, "demo")
    project = e.cfg.allowed_projects["demo"]
    project.identity = admin.identity(e.cwd)
    with patch.object(ba, "witness", return_value="a" * 64):
        first = ba.audit(e.cfg, witnesses=True)
        assert len(first["witnesses"]) == 1
        assert next(iter(first["witnesses"].values()))["status"] == "EXPLICIT_CURRENT"
        assert "witnesses" not in ba.audit(e.cfg)
        project.identity = previous(e.cwd)["identity"]
        second = ba.audit(e.cfg, witnesses=True)
        assert second["counts"]["EXPLICIT_MISMATCH"] == 1
        assert ba.compare(first, second)["same"] == 1
    with patch.object(ba, "witness", return_value="b" * 64):
        changed = ba.audit(e.cfg, witnesses=True)
        assert ba.compare(first, changed)["changed"] == 1
    with patch.object(ba, "witness", side_effect=OSError):
        missing = ba.audit(e.cfg, witnesses=True)
        assert ba.compare(first, missing) == {
            "same": 0,
            "changed": 0,
            "only_before": 1,
            "only_now": 0,
        }
        assert ba.compare(missing, first)["only_now"] == 1
    assert project.identity == previous(e.cwd)["identity"]
    assert str(e.cwd) not in json.dumps(first)


@pytest.mark.parametrize(
    "old",
    [
        None,
        {},
        {"schema": 2, "witnesses": {}},
        {"schema": True, "witnesses": {}},
        {"schema": 1, "witnesses": {"bad": {}}},
        {"schema": 1, "witnesses": {"a" * 64: {"witness": None}}},
    ],
)
def test_bad_baseline(old):
    with pytest.raises(ValueError):
        ba.compare(old, {"schema": 1, "witnesses": {}})


def test_comparison_hides_hashes(repo, monkeypatch, capsys):
    import io
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(ba.policy, "load", lambda: repo.cfg)
    monkeypatch.setattr(sys, "argv", ["test", "--compare-stdin"])
    with patch.object(ba, "witness", return_value="c" * 64):
        baseline = ba.audit(repo.cfg, witnesses=True)
        monkeypatch.setattr(
            sys,
            "stdin",
            SimpleNamespace(buffer=io.BytesIO(json.dumps(baseline).encode())),
        )
        ba.main()
        report = json.loads(capsys.readouterr().out)
        assert report["comparison"]["same"] == 1 and "witnesses" not in report
        assert "c" * 64 not in json.dumps(report)
        monkeypatch.setattr(
            sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"x" * (4 * 1024**2 + 1)))
        )
        with pytest.raises(SystemExit):
            ba.main()
