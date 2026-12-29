"""Private, explicitly recorded inference timings on disposable arithmetic fixtures."""

import json
import shutil
from unittest.mock import patch

import httpx
import pytest

from worker import lab_api, lab_backup
from worker import lab_measurements as measurements
from worker import lab_registry as reg
from worker import lab_release as release
from worker.center import ORIGIN, app_for
from worker.store import Store

from .lab_inference_pilot import TARGET, command, signed_fixture
from .test_lab_inference import batch
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def versions(e):
    return [
        tuple(x)
        for x in e.db.execute(
            "SELECT id,version,digest FROM lab_objects WHERE kind=? ORDER BY version",
            (measurements.KIND,),
        )
    ]


def card(e):
    return lab_api.view(e, "demo")["comparisons"][0]


@host
@run
async def test_cli_permissions_and_scoping(e):
    home = e.root.parent
    _, model = await signed_fixture(e, home)
    inp = reg.encode(batch())
    assert card(e)["inference_state"] == "NOT_RECORDED"
    assert command(home, "benchmark", inp).returncode == 0
    assert (
        command(home, "record-benchmark", b'[{"secret":"never-echo"}]').returncode == 2
    )
    assert not versions(e)
    for i in [1, 2]:
        answer = command(home, "record-benchmark", inp)
        assert answer.returncode == 0 and not answer.stderr
        result = json.loads(answer.stdout)
        key, v, digest = versions(e)[-1]
        assert v == i == result["measurement_version"]
        assert (
            key == model["evaluation"]["comparison"]
            and digest == result["measurement_digest"]
        )
        sample = card(e)["inference"]
        assert (
            sample["version"] == i
            and "scope" not in sample
            and sample["model"] == model["id"]
        )
        assert (
            sample["measurement_digest"] == digest
            and sample["report_digest"] == model["evaluation"]["report_digest"]
        )
        assert sample["digest"] == model["digest"] and sample["rows"] == len(batch())
        assert (
            sample["batch_p95_ms"]
            == result["batch_p95_ms"]
            >= sample["batch_p50_ms"]
            >= 0
        )
        assert sample["process_peak_rss_bytes"] == result["process_peak_rss_bytes"]
    assert reg.fetch(e, reg.scope(e, "demo"), "model", model["id"], 1) == model
    events = [
        json.loads(r[0])
        for r in e.db.execute(
            "SELECT sanitized_payload FROM events WHERE event_type='LAB_INFERENCE_MEASUREMENT' ORDER BY event_id"
        )
    ]
    assert events == [{"status": "RECORDED", "version": v} for v in [1, 2]]
    assert (
        e.db.execute(
            "SELECT count(*) FROM lab_history WHERE kind=?", (measurements.KIND,)
        ).fetchone()[0]
        == 2
    )
    url = "/api/lab/demo"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)), base_url=ORIGIN
    ) as client:
        assert (await client.get(url)).status_code == 401
        client.headers["origin"] = ORIGIN
        for role in ("read", "control"):
            client.cookies.clear()
            pair = (await client.post("/api/session", json={})).json()
            e.pair({"code": pair["code"], "role": role})
            view = await client.get(url)
            if role == "read":
                assert view.status_code == 403
                assert (
                    "LAB_INFERENCE_MEASUREMENT"
                    not in (await client.get("/api/monitor")).text
                )
            else:
                assert view.json()["comparisons"][0]["inference"] == sample
                client.headers["x-csrf"] = (
                    await client.post("/api/session", json={})
                ).json()["csrf"]
                assert (
                    await client.post(
                        url, json={"action": "record-benchmark", "report": sample}
                    )
                ).status_code >= 400
    assert len(versions(e)) == 2


@host
@run
async def test_measurement_invalidations(e):
    directory, model = await signed_fixture(e, e.root.parent)
    ns = reg.scope(e, "demo")
    with patch.object(release, "PUBLIC", directory):
        for _ in range(2):
            measurements.record(e, "demo", TARGET, batch())
        key, v, digest = versions(e)[-1]
        f = reg.path_for(e.root, ns, digest)
        raw = f.read_bytes()
        record = json.loads(raw)
        assert (
            not {
                "issues",
                "flags",
                "score",
                "signature",
                "observations",
                "ratios",
                "rule",
                "reviewer",
            }
            & record.keys()
        )
        assert record["scope"] == ns and record["comparison"] == key
        f.write_bytes(b"{}")
        assert card(e)["inference_state"] == "UNAVAILABLE" and "inference" not in card(
            e
        )
        f.write_bytes(raw)
        comparison = reg.path_for(e.root, ns, model["evaluation"]["report_digest"])
        original = comparison.read_bytes()
        comparison.write_bytes(b"{}")
        assert card(e)["inference_state"] == "UNAVAILABLE"
        comparison.write_bytes(original)
        for override in (
            {"scope": "0" * 64},
            {"model": "a" * 32},
            {"model_version": 2},
            {"comparison": "c" * 64},
            {"version": 1},
            {"digest": "a" * 64},
            {"report_digest": "1" * 64},
            {"environment": "b" * 64},
            {"target": "diag_quota"},
            {"private": "never-echo"},
            {"batch_p95_ms": -1},
        ):
            other = reg.put(e.root, ns, reg.encode(record | override))
            e.db.execute(
                "UPDATE lab_objects SET digest=?,body=json_set(body,'$.digest',?) WHERE kind=? AND version=?",
                (other, other, measurements.KIND, v),
            )
            assert card(e)[
                "inference_state"
            ] == "UNAVAILABLE" and "inference" not in card(e)
        e.db.execute(
            "UPDATE lab_objects SET digest=?,body=json_set(body,'$.digest',?) WHERE kind=? AND version=?",
            (digest, digest, measurements.KIND, v),
        )
        assert card(e)["inference"]["version"] == 2
        release.transition(
            e, "demo", model["id"], "disable", model["digest"], confirmed=True
        )
        assert "inference" not in card(e)


@host
@run
async def test_revoke_after_benchmark(e):
    directory, model = await signed_fixture(e, e.root.parent)
    original = release.benchmark

    def revoked(*args):
        result = original(*args)
        check = model["evaluation"]
        reg.revoke(e, "demo", check["dataset"], check["version"], check["digest"])
        return result

    with patch.object(release, "PUBLIC", directory):
        measurements.record(e, "demo", TARGET, batch())
        assert "inference" in card(e)
        with (
            patch.object(release, "benchmark", side_effect=revoked),
            pytest.raises(ValueError),
        ):
            measurements.record(e, "demo", TARGET, batch())
    assert len(versions(e)) == 1 and "inference" not in card(e)
    assert (
        e.db.execute(
            "SELECT count(*) FROM events WHERE event_type='LAB_INFERENCE_MEASUREMENT'"
        ).fetchone()[0]
        == 1
    )


@host
@run
async def test_recovery_and_broken_blob(e):
    directory, _ = await signed_fixture(e, e.root.parent)
    with patch.object(release, "PUBLIC", directory):
        measurements.record(e, "demo", TARGET, batch())
    reopened = Store(e.cfg, read_only=True)
    try:
        assert versions(reopened) == versions(e)
    finally:
        reopened.db.close()
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "restored")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        lab_backup.verify(dst)
        lab_backup.restrict_restored(e, dst)
        assert versions(dst) == versions(e)
        assert not release.active_slots(dst, reg.scope(e, "demo"))
        reg.path_for(dst.root, reg.scope(e, "demo"), versions(dst)[0][2]).write_bytes(
            b"broken"
        )
        with pytest.raises(ValueError):
            lab_backup.verify(dst)
    finally:
        dst.db.close()


@host
@run
async def test_active_model_before_page_boundary(e):
    directory, model = await signed_fixture(e, e.root.parent)
    ns = reg.scope(e, "demo")
    with patch.object(release, "PUBLIC", directory):
        measurements.record(e, "demo", TARGET, batch())
    # Historical entries sort before the active UUID, which used to fall
    # outside the model page despite having a visible assessment.
    with e.transaction():
        for i in range(100):
            row = model | {"id": f"{i:032x}", "status": "RETIRED"}
            e.db.execute(
                "INSERT INTO lab_objects VALUES(?,?,?,?,?,?)",
                (ns, "model", row["id"], 1, row["digest"], reg.encode(row).decode()),
            )
    result = lab_api.view(e, "demo")
    assert len(result["models"]) == 100
    active = [m for m in result["models"] if m["status"] == "ACTIVE"]
    assert (
        len(active) == 1
        and active[0]["id"] == result["comparisons"][0]["inference"]["model"]
    )
    assert "signature" not in active[0] and "reviewer" not in active[0]


@host
@run
async def test_maintenance_and_late_swap(e):
    from contextlib import contextmanager

    directory, _ = await signed_fixture(e, e.root.parent)
    with patch.object(release, "PUBLIC", directory):
        with e.lock("lab-measurement"), pytest.raises(ValueError, match="busy"):
            measurements.record(e, "demo", TARGET, batch())
        assert not versions(e)
        original = Store.transaction
        replacement = e.root.with_name("replacement")
        other = Store(e.cfg.model_copy(update={"workspace_root": str(replacement)}))
        try:
            e.db.backup(other.db)
        finally:
            other.db.close()

        @contextmanager
        def interleave(writer):
            with original(writer):
                yield
                with pytest.raises(ValueError, match="busy"), e.lock("lab-measurement"):
                    pass
                # Simulate another program replacing the files despite the lock.
                e.root.rename(e.root.with_name("old"))
                replacement.rename(e.root)

        with (
            patch.object(Store, "transaction", interleave),
            pytest.raises(ValueError, match="private database changed"),
        ):
            measurements.record(e, "demo", TARGET, batch())
    fresh = Store(e.cfg, read_only=True)
    try:
        assert not versions(fresh)
    finally:
        fresh.db.close()


@host
@run
async def test_other_project_cannot_replay_measurement(e):
    directory, model = await signed_fixture(e, e.root.parent)
    other = e.cwd.parent / "sibling"
    shutil.copytree(e.cwd, other)
    e.cfg.allowed_projects["sibling"] = e.cfg.allowed_projects["demo"].model_copy(
        update={"path": str(other)}
    )
    e.register(other, "sibling")
    with patch.object(release, "PUBLIC", directory):
        measurements.record(e, "demo", TARGET, batch())
    assert lab_api.view(e, "sibling")["comparisons"] == []
    src, dst = reg.scope(e, "demo"), reg.scope(e, "sibling")
    key, _, digest = versions(e)[0]
    # Even copying the valid artifact and its complete index row shouldn't
    # let another scope attach it to the same report identifier.
    reg.put(e.root, dst, reg.read(e.root, src, digest))
    reg.put(e.root, dst, reg.read(e.root, src, model["evaluation"]["report_digest"]))
    e.db.execute(
        "INSERT INTO lab_objects SELECT ?,kind,id,version,digest,body FROM lab_objects WHERE scope=? AND kind=? AND id=?",
        (dst, src, measurements.KIND, key),
    )
    with pytest.raises(ValueError, match="unbound"):
        measurements.latest(e, dst, model, TARGET)
    assert card(e)["inference"]["model"] == model["id"]
