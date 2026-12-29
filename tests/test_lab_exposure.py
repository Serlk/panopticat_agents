"""Private temporary Lab registries. No live workloads or provider calls."""

from worker import lab_release

from .test_classifier_trial import register
from .test_lab_pilots import holdout, train_reranker
from .test_lab_release import classifier_fixture
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def aliases(e, source, count):
    # Simulate multiple imports of a real fixture from an older installation.
    with e.transaction():
        e.db.executemany(
            """INSERT INTO lab_objects SELECT scope,kind,?,version,digest,json_set(body,'$.id',?)
            FROM lab_objects WHERE kind='dataset' AND id=?""",
            ((f"alias{i}", f"alias{i}", source) for i in range(count)),
        )


@host
@run
async def test_long_classifier_history(e):
    job, *_ = await classifier_fixture(e)
    aliases(e, "external", 513)
    assert register(e, job)["status"] == "READY"


@host
@run
async def test_long_ranking_history(e):
    job = await train_reranker(e)
    holdout(e, 30)
    aliases(e, "reference", 513)
    assert lab_release.evaluate(e, "demo", job, "reference", 1)["status"] == "PASSED"


def test_paged_resume_catches_earlier_keys_and_racing_change(e):
    from unittest.mock import patch

    import pytest
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg
    from worker.store import Store

    from .test_lab_release import independent

    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    independent(e, "external", 0)
    aliases(e, "external", 600)
    with e.transaction():
        for _ in range(4):
            ledger._seed_page(e, ns, "linear")
    assert not ledger._seeded(e, ns, "linear")
    independent(e, "aaa", 1)  # behind the bootstrap cursor
    apply = ledger._apply
    sizes = []

    def interrupt(*args):
        sizes.append(len(args[-1]))
        apply(*args)
        if len(sizes) == 3:
            raise OSError("power loss")

    with patch.object(ledger, "_apply", side_effect=interrupt), pytest.raises(OSError):
        ledger.prepare(e, "demo", ns, "linear")
    assert sizes == [ledger.PAGE] * 3
    assert (
        e.db.execute("SELECT COUNT(*) FROM lab_exposure_pending").fetchone()[0]
        == 602 - 2 * ledger.PAGE
    )
    restarted = Store(e.cfg)
    try:
        ledger.prepare(restarted, "demo", ns, "linear")
        with restarted.transaction():
            ledger.require_current(restarted, ns, "linear")
        independent(e, "race", 2)
        with (
            restarted.transaction(),
            pytest.raises(ValueError, match="history changed"),
        ):
            ledger.require_current(restarted, ns, "linear")
        ledger.prepare(restarted, "demo", ns, "linear")
        with restarted.transaction():
            ledger.require_current(restarted, ns, "linear")
            with pytest.raises(ValueError):
                ledger.require_current(restarted, ns, "rerank")
    finally:
        restarted.db.close()


@host
@run
async def test_old_report_makes_all_current_and_future_aliases_ineligible(e):
    from unittest.mock import patch

    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg

    first = await train_reranker(e, serve=False)
    ns = reg.scope(e, "demo")
    sample = holdout(e, 30)
    ledger.prepare(e, "demo", ns, "rerank")

    def add_alias(name):
        data = reg.fetch(e, ns, "dataset", "reference", 1)
        data.update(id=name, lineage=[reg.sha(name.encode())])
        with e.transaction():
            reg.register(e, "demo", ns, "dataset", data)
        return data

    # Same batch contains both a report and a previously unknown alias.
    before = add_alias("earlier")
    with patch.object(trial, "expose"):
        lab_release.evaluate(e, "demo", first, "reference", 1)
    assert not ledger._has(e, ns, trial.marker(sample))
    ledger.prepare(e, "demo", ns, "rerank")
    assert all(ledger._has(e, ns, trial.marker(d)) for d in [before, sample])
    after = add_alias("later")
    ledger.prepare(e, "demo", ns, "rerank")
    assert ledger._has(e, ns, trial.marker(after))
    with patch.object(reg, "read", side_effect=AssertionError("warm CAS read")):
        ledger.prepare(e, "demo", ns, "rerank")


@host
@run
async def test_unmeasured_then_interrupted_after_bootstrap(e):
    from unittest.mock import patch

    import pytest
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger
    from worker import lab_hypothesis, lab_paired
    from worker import lab_registry as reg

    from .test_lab_paired import another

    first, _, _, sample = await classifier_fixture(e)
    req = await another(e, first, "external")
    criteria = lab_hypothesis.Criteria(
        hypothesis="quality", min_gain=0.01, min_saved_ms=0, max_p95_ms=100
    )
    ns = reg.scope(e, "demo")
    lab_paired.record(e, "demo", req, criteria, plan_only=True)
    ledger.prepare(e, "demo", ns, "linear")
    assert not ledger._has(e, ns, trial.marker(sample))
    with (
        patch.object(trial, "expose"),
        patch.object(lab_paired, "run_once", side_effect=ValueError("broken")),
        pytest.raises(ValueError, match="broken"),
    ):
        lab_paired.record(e, "demo", req, criteria)
    with pytest.raises(ValueError, match="already exposed"):
        register(e, first)
    assert ledger._has(e, ns, trial.marker(sample))
    assert not e.db.execute("SELECT 1 FROM lab_exposure_pending").fetchone()


def test_refuse_if_prior_rights_withdrawn_while_reading(e):
    from unittest.mock import patch

    import pytest
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg

    from .test_lab_registry import seed

    with patch.object(trial, "expose"):
        source = seed(e)
    ns = reg.scope(e, "demo")
    read = reg.read

    def revoked(*args):
        assert not e.db.in_transaction
        result = read(*args)
        reg.revoke(e, "demo", source["id"], 1, source["digest"])
        return result

    with (
        patch.object(reg, "read", side_effect=revoked),
        pytest.raises(ValueError, match="history changed"),
    ):
        ledger.prepare(e, "demo", ns, "linear")
    assert not ledger._has(e, ns, trial.marker(source))
    with pytest.raises(ValueError, match="rights unavailable"):
        ledger.prepare(e, "demo", ns, "linear")
    ledger.prepare(e, "demo", ns, "rerank")
    with e.transaction():
        ledger.require_current(e, ns, "rerank")
        with pytest.raises(ValueError, match="history changed"):
            ledger.require_current(e, ns, "linear")


@host
@run
async def test_alias_after_confirmation_keeps_owner_and_blocks_only_shared_source(e):
    import pytest
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg

    from .test_lab_paired import another
    from .test_lab_pilots import FUSION, rank_rows
    from .test_lab_registry import manifest

    job = await train_reranker(e)
    candidate = (await another(e, job, "reference")).candidate
    ns = reg.scope(e, "demo")
    holdout(e, 30)
    proof = lab_release.evaluate(e, "demo", job, "reference", 1)
    original = reg.fetch(e, ns, "dataset", "reference", 1)
    alias = original | {"id": "alias", "lineage": [reg.sha(b"alias-only")]}
    with e.transaction():
        reg.register(e, "demo", ns, "dataset", alias)
    ledger.prepare(e, "demo", ns, "rerank")
    trial.check_ranking(e, ns, proof["id"], proof["rank_claims"])
    assert ledger._has(e, ns, trial.marker(alias))
    assert lab_release.evaluate(e, "demo", job, "reference", 1) == proof
    for name in ("related", "fresh"):
        records = []
        for s, g, x, y in rank_rows(30):
            x[7] += 40
            records.append(reg.encode({"split": s, "group": name + g, "x": x, "y": y}))
        raw = b"\n".join(records)
        kwargs = {"lineage": alias["lineage"]} if name == "related" else {}
        reg.ingest(
            e,
            manifest(
                raw,
                id=name,
                method="rerank",
                benchmark=FUSION,
                purposes=["evaluate"],
                **kwargs,
            ),
            raw,
        )
    with pytest.raises(ValueError, match="already exposed"):
        lab_release.evaluate(e, "demo", candidate, "related", 1)
    assert lab_release.evaluate(e, "demo", candidate, "fresh", 1)["status"] == "PASSED"


@host
@run
async def test_restore_unexecuted_plan_keeps_holdout_usable(e):
    from worker import lab_backup, lab_hypothesis, lab_paired
    from worker import lab_registry as reg
    from worker.store import Store

    from .test_lab_paired import another

    first, *_ = await classifier_fixture(e)
    req = await another(e, first, "external")
    criteria = lab_hypothesis.Criteria(
        hypothesis="quality", min_gain=0.01, min_saved_ms=0, max_p95_ms=100
    )
    ns = reg.scope(e, "demo")
    plan = lab_paired.record(e, "demo", req, criteria, plan_only=True)
    dst = Store(
        e.cfg.model_copy(update={"workspace_root": str(e.root.parent / "pretrial")})
    )
    try:
        e.db.backup(dst.db)
        lab_backup.verify(e, dst.root)
        lab_backup.restrict_restored(e, dst)
        assert (
            reg.fetch(dst, ns, "paired_plan", plan["id"], 1)["status"] == "HISTORICAL"
        )
        assert register(dst, first)["status"] == "READY"
    finally:
        dst.db.close()


def test_migration_from_registry_without_queue_is_idempotent(e):
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg
    from worker.store import Store

    from .test_lab_release import independent

    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    # Only the disposable SQLite fixture is downgraded.
    e.db.executescript("""
        DROP TRIGGER lab_exposure_insert;
        DROP TRIGGER lab_exposure_update;
        DROP TRIGGER lab_exposure_invalidate;
        DROP TABLE lab_exposure_pending;
        DROP TABLE lab_exposure_scopes;
        DROP INDEX lab_holdout_trial;
        DROP INDEX lab_dataset_content;
    """)
    independent(e, "external", 0)
    aliases(e, "external", 513)
    for _ in range(2):
        reopened = Store(e.cfg)
        try:
            ledger.prepare(reopened, "demo", ns, "linear")
            with reopened.transaction():
                ledger.require_current(reopened, ns, "linear")
            assert (
                reopened.db.execute(
                    "SELECT COUNT(*) FROM lab_objects WHERE kind='dataset'"
                ).fetchone()[0]
                == 514
            )
        finally:
            reopened.db.close()
    assert e.db.execute("SELECT COUNT(*) FROM lab_exposure_scopes").fetchone()[0] == 1
    assert e.db.execute("PRAGMA quick_check").fetchone()[0] == "ok"


def test_reject_conflicting_historical_evidence(e):
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg

    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    plan = {"id": "a" * 64, "version": 1, "digest": "b" * 64, "status": "HISTORICAL"}

    def ready(digest, status="READY"):
        e.db.execute(
            """INSERT INTO lab_history(scope,kind,id,version,status,digest,at)
        VALUES(?,'paired_plan',?,1,?,?,0)""",
            (ns, plan["id"], status, digest),
        )

    # No CAS document exists. Only a sole matching declaration may skip it.
    import pytest

    with pytest.raises(OSError):
        ledger._measurement(e, ns, "linear", "paired_plan", plan)
    ready(plan["digest"])
    assert ledger._measurement(e, ns, "linear", "paired_plan", plan) is None
    ready(plan["digest"], "STARTED")
    with pytest.raises(OSError):
        ledger._measurement(e, ns, "linear", "paired_plan", plan)


def test_one_scope_cannot_drain_or_supply_another_projects_history(e):
    import pytest
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg

    from .test_lab_registry import manifest, sample
    from .test_profiles import add, put

    add(e, "other")
    for project in ("demo", "other"):
        put(e, project)
    ns = reg.scope(e, "demo")
    other = reg.scope(e, "other")
    raw = sample()
    for project in ("demo", "other"):
        ledger.prepare(e, project, reg.scope(e, project), "linear")
    source = reg.ingest(e, manifest(raw, project="demo"), raw)
    assert ledger._has(e, ns, trial.marker(source))
    with pytest.raises(ValueError):
        ledger.prepare(e, "other", ns, "linear")
    ledger.prepare(e, "other", other, "linear")
    with e.transaction():
        ledger.require_current(e, other, "linear")
        with pytest.raises(ValueError, match="history changed"):
            ledger.require_current(e, ns, "linear")
    assert not ledger._has(e, other, trial.marker(source))
    ledger.prepare(e, "demo", ns, "linear")
    with e.transaction():
        ledger.require_current(e, ns, "linear")


def test_late_legacy_report_cannot_race_final_reservation(e):
    import pytest
    from worker import classifier_trial as trial
    from worker import lab_exposure as ledger
    from worker import lab_registry as reg
    from worker.store import Store

    e.register(e.cwd, "demo")
    ns = reg.scope(e, "demo")
    source = holdout(e, 30)
    ledger.prepare(e, "demo", ns, "rerank")
    legacy = Store(e.cfg, existing=True)
    try:
        # Legacy client uses the existing database without re-initializing schema.
        with legacy.transaction():
            report = {"test_digest": source["digest"], "target": "fusion_relevance"}
            digest = reg.put(e.root, ns, reg.encode(report))
            reg.register(
                legacy,
                "demo",
                ns,
                "comparison",
                {
                    "id": "a" * 64,
                    "version": 1,
                    "digest": digest,
                    "report": report,
                    "status": "PASSED",
                },
            )
        with pytest.raises(ValueError, match="history changed"), e.transaction():
            trial.reserve_ranking(e, ns, [trial.marker(source)], "b" * 64)
        ledger.prepare(e, "demo", ns, "rerank")
        with pytest.raises(ValueError, match="already exposed"), e.transaction():
            trial.reserve_ranking(e, ns, [trial.marker(source)], "b" * 64)
    finally:
        legacy.db.close()
