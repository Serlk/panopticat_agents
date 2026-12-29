"""Owner import tests. Synthetic fixtures in temporary project scopes only."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from worker import lab_backup, runtime
from worker import lab_parquet as reader
from worker import lab_registry as reg

from .test_lab_registry import manifest, sample
from .test_system import e as e  # noqa: PLC0414


def parquet(raw, **changes):
    return manifest(raw, format="parquet", **changes)


def test_require_rights_and_fingerprint_before_parquet(e):
    e.register(e.cwd, "demo")
    raw = b"not a dataset"

    with patch.object(reader, "decode", side_effect=AssertionError):
        assert (
            reg.ingest(e, parquet(raw, consent=False), raw)["reason"]
            == "unverified_rights"
        )
        with pytest.raises(ValueError, match="wrong fingerprint"):
            reg.ingest(e, parquet(raw, version=2), raw + b"!")


def test_plain_text_cannot_pose_as_binary():
    with pytest.raises(ValueError):
        reg.rows(sample(), "parquet", "linear")


def test_reader_unavailable_does_not_consume_version(e, tmp_path):
    e.register(e.cwd, "demo")
    raw = b"opaque"
    with (
        patch.object(reader, "PACKAGES", tmp_path / "absent"),
        pytest.raises(reader.Unavailable),
    ):
        reg.ingest(e, parquet(raw), raw)
    assert not reg.entries(e, reg.scope(e, "demo"), "dataset")
    with patch.object(reader, "decode", return_value=(sample(), {})):
        assert reg.ingest(e, parquet(raw), raw)["version"] == 1


def test_expired_during_decode(e):
    e.register(e.cwd, "demo")
    raw = b"opaque"
    info = parquet(raw)
    now = info.expires - 10

    def slow(*_):
        nonlocal now
        now = info.expires
        return sample(), {}

    with (
        patch.object(reader, "decode", slow),
        patch.object(reg.time, "time", lambda: now),
        patch.object(reg, "put", side_effect=AssertionError),
    ):
        obj = reg.ingest(e, info, raw)
    assert obj["status"] == "QUARANTINED" and not obj["rows"] and not obj["train"]


def test_invalid_wheel_never_creates_install(tmp_path):
    wheel = tmp_path / "fake.whl"
    wheel.write_bytes(b"fixture")
    with (
        patch.object(reader, "PACKAGES", tmp_path / "empty"),
        pytest.raises(ValueError),
    ):
        reader.install(wheel)
    assert not (tmp_path / "empty").exists()


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError(),
        runtime.Failure("output_limit"),
        OSError(),
        MemoryError(),
        (75, b"", b""),
        (-9, b"", b""),
    ],
)
def test_runtime_failure_is_retryable(e, failure):
    raw = b"opaque"
    e.register(e.cwd, "demo")
    with (
        patch.object(reader, "verify"),
        patch.object(
            runtime,
            "run",
            **(
                {"return_value": failure}
                if isinstance(failure, tuple)
                else {"side_effect": failure}
            ),
        ),
        pytest.raises(reader.Unavailable),
    ):
        reg.ingest(e, parquet(raw), raw)
    assert not reg.entries(e, reg.scope(e, "demo"), "dataset")


def test_reader_snapshot_and_tighter_project_limits(e, tmp_path):
    from .test_profiles import put

    put(
        e,
        kind="infrastructure",
        text="task_timeout_seconds=8\n[resources]\nmemory_mb=320\ncpu_percent=25\nsnapshot_mb=1",
    )
    original = e.cfg.model_dump()
    driver = tmp_path / "source.py"
    driver.write_bytes(b"fixture")
    snapshots = []

    async def run(cfg, args, data, bound, timeout):
        assert (
            cfg.resource_limits.memory_mb == 320
            and cfg.resource_limits.cpu_percent == 25
        )
        assert timeout == 8 and bound == 1024**2
        path = Path(args[args.index("/reader.py") - 1])
        snapshots.append(path)
        driver.write_bytes(b"updated")
        assert path.read_bytes() == b"fixture"
        return 0, sample(), b""

    with (
        patch.object(reader, "verify"),
        patch.object(reader, "READER", driver),
        patch.object(runtime, "run", side_effect=run),
    ):
        oversized = b"x" * (1024**2 + 1)
        with pytest.raises(reader.Unavailable):
            reg.ingest(e, parquet(oversized), oversized)
        raw = b"opaque"
        obj = reg.ingest(e, parquet(raw), raw)
    assert obj["decoder"]["reader_sha256"] == reg.sha(b"fixture")
    assert len(snapshots) == 1 and not snapshots[0].exists()
    assert original == e.cfg.model_dump()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    location = os.environ.get("LAB_PARQUET_RUNTIME")
    if os.environ.get("TEST_ISOLATION") != "1" or not location:
        pytest.skip(
            "needs isolated user systemd, bwrap and the pinned PyArrow test runtime"
        )
    directory = tmp_path_factory.mktemp("synthetic")
    with patch.object(reader, "PACKAGES", Path(location)):
        reader.verify()
        subprocess.run(
            [
                "/usr/bin/python3",
                "-I",
                "-S",
                "-B",
                str(Path(__file__).with_name("parquet_samples.py")),
                location,
                str(directory),
            ],
            check=True,
            timeout=20,
            env={"PATH": "/usr/bin"},
        )
        yield lambda name: (directory / (name + ".parquet")).read_bytes()


def test_formats_share_one_canonical_object(e, files):
    e.register(e.cwd, "demo")
    data = sample()
    csv = b"split,group,x,y\n" + b"\n".join(
        f"{r['split']},{r['group']},{r['x']},{r['y']}".encode()
        for r in map(json.loads, data.splitlines())
    )
    items = [("csv", csv), ("jsonl", data)] + [
        ("parquet", files(n)) for n in ("good", "float", "plain", "repeated")
    ]
    inputs = []
    for i, (fmt, raw) in enumerate(items, 1):
        m = manifest(raw, format=fmt, version=i, purposes=["evaluate"])
        obj = reg.ingest(e, m, raw)
        assert obj["status"] == "READY" and obj["rows"] == 4 and not obj["train"]
        assert obj["source_sha256"] == reg.sha(raw) and obj["lineage"] == [reg.sha(raw)]
        inputs.append(obj)
    assert len({o["digest"] for o in inputs}) == 1
    assert len({o["source_sha256"] for o in inputs}) == len(inputs)
    assert lab_backup.verify(e) == 1
    assert "pyarrow" not in sys.modules


@pytest.mark.parametrize(
    "name",
    [
        "extra",
        "metadata",
        "boolean",
        "missing",
        "infinite",
        "wide",
        "text",
        "external",
        "groups",
        "overflow",
        "sensitive",
        "leak",
    ],
)
def test_quarantine(e, files, name):
    e.register(e.cwd, "demo")
    raw = files(name)
    with patch.object(reg, "put", side_effect=AssertionError):
        obj = reg.ingest(e, parquet(raw), raw)
    assert obj["status"] == "QUARANTINED" and obj["reason"] == "invalid_data"
    assert not obj["train"] and not obj["evaluate"] and not obj["rows"]


def test_truncation_and_page_checksum(e, files):
    e.register(e.cwd, "demo")
    raw = files("plain")
    # Change a valid group name in the page payload, leaving the footer intact.
    assert b"fixture2" in raw
    damaged = raw.replace(b"fixture2", b"fixture9", 1)
    for version, buf in enumerate([raw[:-1], damaged], 1):
        assert (
            reg.ingest(e, parquet(buf, version=version), buf)["status"] == "QUARANTINED"
        )


def test_rerank_and_revocation(e, files):
    e.register(e.cwd, "demo")
    raw = files("rerank")
    item = reg.ingest(e, parquet(raw, method="rerank"), raw)
    assert item["train"] and item["evaluate"] and item["rows"] == 6
    data = reg.read(e.root, reg.scope(e, "demo"), item["digest"])
    assert len(json.loads(data)) == 6
    assert not reg.revoke(e, "demo", "fixture", 1, item["digest"])["train"]


def test_physical_row_limit_precedes_deduplication():
    with pytest.raises(ValueError, match="row limit"):
        reg.rows((sample() + b"\n") * 2501, "jsonl", "linear")


@pytest.mark.parametrize(("name", "method"), [("good", "linear"), ("rerank", "rerank")])
def test_cpu_candidate_from_parquet(e, files, name, method):
    import asyncio

    from worker import lab_jobs as jobs

    e.register(e.cwd, "demo")
    raw = files(name)
    data = reg.ingest(e, parquet(raw, method=method), raw)
    assert data["decoder"]["wheel_sha256"] == reader.WHEEL
    req = jobs.Start(
        action="start",
        dataset="fixture",
        version=1,
        digest=data["digest"],
        method=method,
        epochs=1,
        seed=5,
        confirmed=True,
        request_id="f" * 32,
    )
    job = jobs.launch(e, "demo", req)
    with patch.object(e.providers, "choose", side_effect=AssertionError):
        asyncio.run(e.schedule(job))
    result = jobs.get(e, job)
    assert result["status"] == "COMPLETED"
    assert reg.fetch(e, result["scope"], "model", job, 1)["status"] == "CANDIDATE"


def test_reject_tampered_reader(tmp_path):
    tmp_path.chmod(0o700)
    (tmp_path / "unexpected.py").write_text("raise AssertionError()")
    with patch.object(reader, "PACKAGES", tmp_path), pytest.raises(ValueError):
        reader.verify()


def test_owner_cli_retries_after_offline_install(e, files, tmp_path):
    wheel = os.environ.get("LAB_PARQUET_WHEEL")
    if not wheel:
        pytest.skip("needs pinned local test wheel")
    e.register(e.cwd, "demo")
    home = tmp_path / "test-home"
    cfg = home / ".config/kimi-worker/config.toml"
    cfg.parent.mkdir(parents=True, mode=0o700)
    cfg.write_text(
        (reg.ROOT / "config.example.toml")
        .read_text()
        .replace("~/.local/state/kimi-worker", str(e.root))
        .replace("~/.local/share/kimi-worker-demo", str(e.cwd))
    )
    source = tmp_path / "numbers.parquet"
    source.write_bytes(files("good"))
    info = tmp_path / "manifest.json"
    info.write_bytes(reg.encode(parquet(source.read_bytes()).model_dump()))
    for path in (source, info):
        path.chmod(0o600)

    def cli(module, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "worker." + module, *args],
            check=False,
            cwd=reg.ROOT,
            env={"HOME": str(home), "PATH": "/usr/bin"},
            capture_output=True,
            timeout=30,
        )

    def ingest():
        return cli("lab_registry", info, source, "--attest-independent-rights")

    missing = ingest()
    assert missing.returncode != 0 and b"Parquet decoder unavailable" in missing.stderr
    assert not reg.entries(e, reg.scope(e, "demo"), "dataset")
    assert cli("lab_parquet", "--install-wheel", wheel).returncode == 0
    assert cli("lab_parquet", "--install-wheel", wheel).returncode != 0
    assert cli("lab_parquet").returncode == 0
    result = ingest()
    assert result.returncode == 0 and json.loads(result.stdout)["status"] == "READY"
    assert not result.stderr and b"fixture" not in result.stdout
    assert ingest().returncode != 0
    assert len(reg.entries(e, reg.scope(e, "demo"), "dataset")) == 1
    assert source.read_bytes() == files("good")
