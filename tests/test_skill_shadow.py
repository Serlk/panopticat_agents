"""Approved synthetic labels on temporary projects, no installation or provider."""

import json
import shutil
from unittest.mock import patch

from worker import lab_backup, memory
from worker import lab_registry as reg
from worker import skill_trial as trial

from .test_profiles import add, put
from .test_rag_reports import client, pair
from .test_skill_graph import update
from .test_skill_trial import HISTORY, PATH, request, sample, statuses
from .test_static_read import setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


async def origin(e, c):
    c.headers["x-csrf"] = await pair(e, c, "control")
    s = sample(e)
    s["cases"][0].update(query="wheel adhesion", expected=["physics"])
    s["cases"][1].update(query="slippery contact", expected=["physics"])
    result = await request(c, s, await request(c, s))
    assert result["metrics"]["proposal"]["no_terms"] == 2
    return result


def candidate(e, source, desc="traction friction сцепление"):
    s = sample(e)
    for i, (query, case) in enumerate(
        zip(("traction", "friction", "sockets", "dates"), s["cases"], strict=True)
    ):
        case.update(
            query=query, family=f"next-{i}", expected=["physics"] if i < 2 else []
        )
    s["candidate"] = {
        "source": source["receipt"],
        "name": "physics",
        "description": desc,
    }
    return s


async def reject(c, s, path=PATH, plan=None):
    data = {"action": "register", "sample": s}
    if plan:
        data.update(action="run", receipt=plan["receipt"])
    r = await c.post(path, json=data)
    assert r.status_code == 409, r.status_code


@host
@run
async def test_proposal_fresh_preview_private_and_idempotent(e):
    paths = setup(e)
    before = {n: p.read_bytes() for n, p in paths.items()}
    async with client(e) as c:
        with patch.object(memory, "embed", side_effect=AssertionError):
            source = await origin(e, c)
            s = candidate(e, source)
            ready = await request(c, s)
            d = s["candidate"]["description"]
            assert ready["shadow"]["source"] == source["receipt"]
            delta = len(d.encode()) - len(b"read fixture")
            assert ready["shadow"]["skill_bytes_delta"] == delta
            done = await request(c, s, ready)
            assert done == await request(c, s, ready)
        metrics = done["metrics"]
        assert metrics["finding"]["status"] == "REVIEW_CANDIDATE"
        assert metrics["arms"]["description"]["paired"] == {
            "gains": 2,
            "losses": 0,
            "ties": 2,
        }
        assert metrics["arms"]["description"]["mandatory_retained"] == 4
        assert metrics["finding"]["bytes_delta"] == 2 * (len(before["physics"]) + delta)
        assert not metrics.get("proposal")
        assert statuses(e) == ["READY", "STARTED", "RECORDED"] * 2
        assert lab_backup.verify(e) == 4 and not e.all()
        assert {n: p.read_bytes() for n, p in paths.items()} == before
        response = await c.post(PATH, json=HISTORY)
        assert response.json()["items"] == [done, source]
        dumped = response.text + json.dumps(
            [list(r) for r in e.db.execute("SELECT * FROM lab_history")]
        )
        ns = reg.scope(e, "demo")
        for digest, body in e.db.execute(
            "SELECT digest,body FROM lab_objects WHERE scope=?", (ns,)
        ):
            dumped += reg.read(e.root, ns, digest).decode() + body
        assert not any(
            term in dumped
            for term in ("physics", "adhesion", "сцепление", "traction", "next-0")
        )
        lab_backup.restrict_restored(e, e)
        hist = (await c.post(PATH, json=HISTORY)).json()["items"]
        assert [x["status"] for x in hist] == ["HISTORICAL"] * 2
        await reject(c, s)


@host
@run
async def test_signal_threshold_and_missing_source(e):
    setup(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)
        source = await request(c, s, await request(c, s))
        assert source["metrics"]["arms"]["lexical"]["no_terms"] == 1
        assert "proposal" not in source["metrics"]
        await reject(c, candidate(e, source))
        assert statuses(e) == ["READY", "STARTED", "RECORDED"]
        s = candidate(e, source)
        del s["candidate"]
        s["cases"][0].update(query="physics")
        s["cases"][1].update(query="physics review")
        s["cases"][2].update(query="read fixture")
        s["cases"][3].update(query="geometry audit")
        other = await request(c, s, await request(c, s))
        assert other["metrics"]["proposal"]["false_controls"] == 2


@host
@run
async def test_reject_reuse_wrong_binding_hidden_and_unsafe(e):
    setup(e)
    async with client(e) as c:
        source = await origin(e, c)
        s = candidate(e, source)
        for fields in [
            {"k": 2},
            {"npu": True},
            {"category": "research"},
            {"agent": "kimi"},
            {"revision": "a" * 40},
        ]:
            await reject(c, s | fields)
        for fields in [
            {"name": "verify"},
            {"name": "worker-only"},
            {"name": "unknown"},
            {"source": "c" * 64},
            {"description": "read fixture"},
            {"description": "x\n---"},
            {"description": "token=mocksecret"},
            {"description": "  test  test"},
            {"description": "mcp__codex task"},
            {"description": "x" * 211},
        ]:
            await reject(c, s | {"candidate": s["candidate"] | fields})
        for fields in [{"query": " WHEEL   ADHESION "}, {"family": "FAMILY-1"}]:
            await reject(c, s | {"cases": [s["cases"][0] | fields, *s["cases"][1:]]})
        e.daemon = True
        add(e, "second")
        roots = e.root / "profile-skills/projects"
        shutil.copytree(roots / "demo", roots / "second")
        put(
            e,
            pid="second",
            kind="godot_game",
            text='[skills]\nshared=["geometry","physics","verify"]\ncodex=["client-only"]\nkimi=["worker-only"]\n[routing.testing]\nrequired_skills=["verify"]',
        )
        with patch.object(
            trial.skill_shadow, "evidence", wraps=trial.skill_shadow.evidence
        ) as check:
            await reject(
                c,
                s | {"revision": memory.head(memory.scope(e, "second", False)[2])},
                PATH.replace("demo", "second"),
            )
            assert check.call_count == 1 and check.call_args.args[1] == reg.scope(
                e, "second"
            )
            assert not e.db.execute(
                "SELECT 1 FROM lab_objects WHERE scope=? AND digest=?",
                (reg.scope(e, "second"), source["receipt"]),
            ).fetchone()
        assert statuses(e) == ["READY", "STARTED", "RECORDED"]
        ready = await request(c, s)
        await reject(c, candidate(e, source, "different description"), plan=ready)
        assert statuses(e)[-1] == "READY"


@host
@run
async def test_shadow_regression_controls_and_budget(e):
    paths = setup(e)
    bound = paths["physics"].stat().st_size + paths["verify"].stat().st_size
    update(e, f"[skill_policy]\nmax_bytes={bound}")
    async with client(e) as c:
        source = await origin(e, c)
        s = candidate(e, source)
        s["cases"][0]["query"] = "physics"
        done = await request(c, s, await request(c, s))
        arms = done["metrics"]["arms"]
        assert arms["description"]["expected"] == arms["lexical"]["expected"] == 2
        assert arms["description"]["paired"]["losses"] == 1
        assert done["metrics"]["finding"]["status"] == "REGRESSION"


@host
@run
async def test_shadow_negative_controls_and_no_effect(e):
    setup(e)
    async with client(e) as c:
        source = await origin(e, c)
        for i, (desc, outcome) in enumerate(
            [
                ("traction friction dates", "REGRESSION"),
                ("traction alone", "INCONCLUSIVE"),
            ]
        ):
            s = candidate(e, source, desc)
            for case in s["cases"]:
                case["query"] += f" round{i}"
                case["family"] += str(i)
            done = await request(c, s, await request(c, s))
            assert done["metrics"]["finding"]["status"] == outcome


@host
@run
async def test_tamper_source_or_move_same_bytes_to_type_scope(e):
    paths = setup(e)
    async with client(e) as c:
        source = await origin(e, c)
        s = candidate(e, source)
        digest = e.db.execute(
            "SELECT digest FROM lab_objects WHERE kind=?", (trial.REPORT,)
        ).fetchone()[0]
        path = reg.path_for(e.root, reg.scope(e, "demo"), digest)
        saved = path.read_bytes()
        path.write_bytes(b"{}")
        await reject(c, s)
        path.write_bytes(saved)
        plan = await request(c, s)
        dest = e.root / "profile-skills/types/godot_game/shared/physics/SKILL.md"
        dest.parent.mkdir(parents=True, mode=0o700)
        paths["physics"].rename(dest)
        await reject(c, s, plan=plan)
        assert statuses(e)[-1] == "READY"


@host
@run
async def test_catalog_drift_during_comparison(e):
    paths = setup(e)
    async with client(e) as c:
        s = candidate(e, await origin(e, c))
        ready = await request(c, s)
        real = trial.assess

        def drift(*args):
            result = real(*args)
            path = paths["geometry"]
            path.write_bytes(path.read_bytes().replace(b"Use units", b"New units"))
            return result

        with patch.object(trial, "assess", side_effect=drift):
            await reject(c, s, plan=ready)
        assert statuses(e)[-1] == "INTERRUPTED"
        assert lab_backup.verify(e) == 3


@host
@run
async def test_history_does_not_offer_stale_proposals(e):
    paths = setup(e)
    async with client(e) as c:
        source = await origin(e, c)
        with patch.object(trial.rag_trial, "methodology", return_value="f" * 64):
            hist = (await c.post(PATH, json=HISTORY)).json()["items"]
            assert hist == [source | {"stale_source": True}]
        path = paths["physics"]
        original = path.read_bytes()
        path.write_bytes(original.replace(b"Use units", b"New units"))
        hist = (await c.post(PATH, json=HISTORY)).json()["items"]
        assert hist == [source | {"stale_source": True}]
        await reject(c, candidate(e, source))
        path.write_bytes(original)
        assert (await c.post(PATH, json=HISTORY)).json()["items"] == [source]


@host
@run
async def test_gap_counts_cases_beyond_the_shortlist(e):
    from .test_skill_trial import large_catalog

    large_catalog(e)
    async with client(e) as c:
        c.headers["x-csrf"] = await pair(e, c, "control")
        s = sample(e)
        for case, q in zip(s["cases"][:2], ["traction", "adhesion"], strict=True):
            case.update(query=q, expected=["module025"])
        r = await request(c, s, await request(c, s))
        assert r["metrics"]["arms"]["lexical"]["missed_shortlist"] == 2
        assert r["metrics"]["proposal"]["no_terms"] == 2
