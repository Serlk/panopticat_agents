"""Private batch scoring, read concurrency and fail-closed revalidation."""

import json
import os
import shutil
import sqlite3
import time
from unittest.mock import patch

import pytest

from worker import lab_backup, lab_pilots
from worker import lab_registry as reg
from worker import lab_release as release
from worker.store import Store

from .lab_inference_pilot import TARGET, command, signed_fixture
from .test_lab_diagnostics import observation
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def batch():
    return [observation(TARGET, i) for i in [3, 0, 1, 1, 2]]


def test_preflight_limits():
    for value in (
        None,
        {},
        [],
        [0] * 33,
        ["a" * 8192],
        ["a" * 8000] * 9,
        [float("inf")],
    ):
        with pytest.raises(ValueError):
            release.validate_batch("linear", value)
    row = {"issues": {str(k): [] for k in range(64)}}
    release.validate_batch("diag_known_issue", [row, row])
    with pytest.raises(ValueError):
        release.validate_batch("diag_known_issue", [row] * 3)


def test_source_replacement(tmp_path):
    module = tmp_path / "fixture.py"
    source = "def example():\n    return 3\n"
    module.write_text(source)
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("arithmetic", module)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    assert lab_pilots.scoring_sources((loaded.example,)) == (source,)
    before = module.stat()
    module.write_text(source.replace("3", "4"))
    os.utime(module, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="scoring sources changed"):
        lab_pilots.scoring_sources((loaded.example,))
    lab_pilots._definitions.cache_clear()
    assert lab_pilots.scoring_sources((loaded.example,)) == (source.replace("3", "4"),)


def test_absent_store_is_not_created(e):
    e.cfg.workspace_root = str(e.root.parent / "not-created")
    with pytest.raises(OSError):
        Store(e.cfg, read_only=True)
    assert not e.cfg.state.exists()


@host
@run
async def test_batch_cli_and_integrity(e):
    home = e.root.parent
    directory, model = await signed_fixture(e, home)
    values = batch()
    reader = Store(e.cfg, read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        reader.db.execute("DELETE FROM lab_objects WHERE 0")

    def call():
        return release.predict_batch(reader, "demo", TARGET, values)

    try:
        with patch.object(release, "PUBLIC", directory):
            expected = [release.predict(e, "demo", TARGET, row) for row in values]
            with patch.object(release, "verify", wraps=release.verify) as check:
                assert call() == expected and check.call_count == 1
            reply = command(home, "predict-batch", reg.encode(values))
            assert reply.returncode == 0 and json.loads(reply.stdout) == expected
            for raw in (
                reg.encode(values + [{"private": "forbidden_value"}]),
                b'[{"a":1,"a":2}]',
                b" " * 65537,
            ):
                refused = command(home, "predict-batch", raw)
                assert (
                    refused.returncode == 2
                    and not refused.stdout
                    and b"forbidden_value" not in refused.stderr
                )
            ns = reg.scope(e, "demo")
            key = directory / (ns + ".pub")
            files = [key] + [
                reg.path_for(e.root, ns, h)
                for h in (
                    model["digest"],
                    model["source"],
                    model["evaluation"]["digest"],
                    model["evaluation"]["report_digest"],
                )
            ]
            for path in files:
                content = path.read_bytes()
                path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
                with pytest.raises(ValueError):
                    call()
                path.write_bytes(content)
                assert call() == expected
            with (
                patch.object(release.time, "time", return_value=time.time() + 3700),
                pytest.raises(ValueError),
            ):
                call()
            real = release._score

            def swap(*args):
                result = real(*args)
                key.write_bytes(b"X" * 32)
                return result

            with (
                patch.object(release, "_score", side_effect=swap),
                pytest.raises(ValueError, match="review or runtime"),
            ):
                call()
    finally:
        reader.db.close()


@host
@run
async def test_wal_writer_and_late_revocation(e):
    directory, model = await signed_fixture(e, e.root.parent)
    reader = Store(e.cfg, read_only=True)
    e.db.execute("PRAGMA busy_timeout=0")

    def call():
        return release.predict_batch(reader, "demo", TARGET, batch())

    try:
        with patch.object(release, "PUBLIC", directory):
            original = release.active
            count = 0

            def concurrent(*args):
                nonlocal count
                count += 1
                if count == 1:
                    # Writer commits while evaluation is reading the initial snapshot.
                    with e.transaction():
                        e.emit("LAB_TEST", source="fixture", project="demo")
                return original(*args)

            with patch.object(release, "active", side_effect=concurrent):
                assert len(call()) == 5 and count >= 2

            def late(*args):
                nonlocal count
                count += 1
                if count == 2:
                    # First SELECT of the final read has already pinned its view.
                    check = model["evaluation"]
                    reg.revoke(
                        e, "demo", check["dataset"], check["version"], check["digest"]
                    )
                return original(*args)

            count = 0
            with (
                patch.object(release, "active", side_effect=late),
                pytest.raises(ValueError),
            ):
                call()
            assert count >= 2 and not reader.db.in_transaction
            with pytest.raises(ValueError):
                call()
    finally:
        reader.db.close()


@host
@run
async def test_disable_and_expiry_mid_batch(e):
    directory, model = await signed_fixture(e, e.root.parent)
    reader = Store(e.cfg, read_only=True)
    original = release._score
    changed = False

    def score(*args):
        nonlocal changed
        changed = True
        return original(*args)

    def call():
        return release.predict_batch(reader, "demo", TARGET, batch())

    try:
        with patch.object(release, "PUBLIC", directory):
            now = time.time()
            with (
                patch.object(release, "_score", side_effect=score),
                patch.object(
                    release.time,
                    "time",
                    side_effect=lambda: now + 3700 if changed else now,
                ),
                pytest.raises(ValueError),
            ):
                call()

            def disable(*args):
                if not changed:
                    release.transition(
                        e,
                        "demo",
                        model["id"],
                        "disable",
                        model["digest"],
                        confirmed=True,
                    )
                return score(*args)

            changed = False
            with (
                patch.object(release, "_score", side_effect=disable),
                pytest.raises(ValueError),
            ):
                call()
            assert changed and not reader.db.in_transaction
    finally:
        reader.db.close()


@host
@run
async def test_restore_during_prediction(e):
    directory, _ = await signed_fixture(e, e.root.parent)
    reader = Store(e.cfg, read_only=True)
    replacement = e.root.with_name("restored")
    shutil.copytree(e.root, replacement, ignore=shutil.ignore_patterns("state.sqlite*"))
    restored = Store(e.cfg.model_copy(update={"workspace_root": str(replacement)}))
    try:
        e.db.backup(restored.db)
        lab_backup.restrict_restored(e, restored)
    finally:
        restored.db.close()
    original = release._score

    def restore(*args):
        e.root.rename(e.root.with_name("before-restore"))
        replacement.rename(e.root)
        return original(*args)

    try:
        with patch.object(release, "PUBLIC", directory):
            with (
                patch.object(release, "_score", side_effect=restore),
                pytest.raises(ValueError, match="private database changed"),
            ):
                release.predict(reader, "demo", TARGET, batch()[0])
            for handle in (e, reader):
                with pytest.raises(ValueError, match="private database changed"):
                    release.predict(handle, "demo", TARGET, batch()[0])
            fresh = Store(e.cfg, read_only=True)
            try:
                with pytest.raises(ValueError, match="no eligible model"):
                    release.predict(fresh, "demo", TARGET, batch()[0])
            finally:
                fresh.db.close()
    finally:
        reader.db.close()


@host
@run
async def test_bounded_retries_during_wal_churn(e):
    directory, _ = await signed_fixture(e, e.root.parent)
    reader = Store(e.cfg, read_only=True)
    original = release.active

    def churn(*args):
        with e.transaction():
            e.emit("LAB_TEST", source="fixture", project="demo")
        return original(*args)

    try:
        with (
            patch.object(release, "PUBLIC", directory),
            patch.object(release, "active", side_effect=churn) as reads,
            pytest.raises(ValueError, match="unstable prediction binding"),
        ):
            release.predict_batch(reader, "demo", TARGET, batch())
        assert reads.call_count == 4 and not reader.db.in_transaction
    finally:
        reader.db.close()


@host
@run
async def test_owner_benchmark(e):
    home = e.root.parent
    directory, model = await signed_fixture(e, home)
    values = batch()
    reply = command(home, "benchmark", reg.encode(values))
    assert reply.returncode == 0 and not reply.stderr
    report = json.loads(reply.stdout)
    assert set(report) == {
        "model",
        "digest",
        "target",
        "rows",
        "repetitions",
        "repeatable",
        "batch_p50_ms",
        "batch_p95_ms",
        "batch_cpu_mean_ms",
        "process_peak_rss_bytes",
    }
    assert report["model"] == model["id"] and report["digest"] == model["digest"]
    assert report["target"] == TARGET and report["rows"] == len(values)
    assert report["repetitions"] == 20 and report["repeatable"]
    assert report["batch_p95_ms"] >= report["batch_p50_ms"] > 0
    assert report["batch_cpu_mean_ms"] > 0 and report["process_peak_rss_bytes"] > 0
    with patch.object(release, "PUBLIC", directory):
        original = release._score

        def drift(*args):
            result = original(*args)
            if drifting.call_count > len(values):
                result["score"] += 0.001
            return result

        with (
            patch.object(release, "_score", side_effect=drift) as drifting,
            pytest.raises(ValueError, match="non-repeatable"),
        ):
            release.benchmark(e, "demo", TARGET, values)
        with (
            patch.object(release.time, "monotonic", side_effect=[0, 6]),
            pytest.raises(ValueError, match="budget"),
        ):
            release.benchmark(e, "demo", TARGET, values)
        release.transition(
            e, "demo", model["id"], "disable", model["digest"], confirmed=True
        )
    refused = command(home, "benchmark", reg.encode(values))
    assert refused.returncode == 2 and not refused.stdout


def test_peak_rss_unavailable():
    from io import StringIO

    for status in ("Name: python", "VmHWM: N/A kB", "VmHWM: 33 GB", "VmHWM: -10 kB"):
        with patch.object(release.Path, "open", return_value=StringIO(status)):
            assert release.process_peak_rss() is None
    with patch.object(release.Path, "open", side_effect=PermissionError):
        assert release.process_peak_rss() is None


@host
@run
async def test_batch_reranker(e):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from .test_lab_pilots import holdout, rank_rows, train_reranker

    job = await train_reranker(e)
    holdout(e, 30)
    assert release.evaluate(e, "demo", job, "reference", 1)["status"] == "PASSED"
    scope = reg.scope(e, "demo")
    key = Ed25519PrivateKey.generate()

    def model():
        return reg.fetch(e, scope, "model", job, 1)

    def change(action, **kw):
        release.transition(e, "demo", job, action, model()["digest"], **kw)

    with patch.object(
        release, "reviewer", return_value=key.public_key().public_bytes_raw()
    ):
        change("shadow")
        change("approve", signature=key.sign(release.challenge(scope, model())))
        change("activate", confirmed=True)
        rows = [row for _, _, row, _ in rank_rows(3)]
        assert release.predict_batch(e, "demo", "rerank", rows) == [
            release.predict(e, "demo", "rerank", row) for row in rows
        ]
        rows[-1][5] = 2
        with pytest.raises(ValueError):
            release.predict_batch(e, "demo", "rerank", rows)
