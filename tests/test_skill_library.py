"""Private temporary skill trees. No live hardware, cloud or owner data."""

import asyncio
import hashlib
import json
import time
from unittest.mock import patch

import httpx
import pytest
from worker import context, local_order, memory, profiles, server, workload_cost
from worker import skill_duplicates as dup
from worker import skill_library as lib
from worker.center import ORIGIN, app_for
from worker.engine import Engine

from .test_memory import vector
from .test_profiles import add, put
from .test_providers import configure
from .test_rag_advisor import prepare
from .test_static_read import setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def skill(e, pid, name, description="Review test behavior", body="PRIVATE_BODY"):
    base = e.root / "profile-skills"
    d = (base / "projects" / pid if pid else base / "common") / "shared" / name
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    f = d / "SKILL.md"
    f.write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n")
    f.chmod(0o600)
    return f


def pair(e, action=None, *, cross=True):
    c, k = prepare(e, action)
    first = skill(e, "demo", "alpha", "Verify project test behavior")
    if cross:
        add(e, "next")
        e.cfg.allowed_projects["next"].providers = ["codex", "kimi"]
    other = "next" if cross else "demo"
    second = skill(e, other, "beta", "Review expected test behavior")
    put(
        e,
        text='[skills]\nshared=["alpha"]'
        if cross
        else '[skills]\nshared=["alpha","beta"]',
    )
    if cross:
        put(e, pid=other, text='[skills]\nshared=["beta"]')
    dup.configure(e, True)
    return c, k, first, second


async def encoder(inputs):
    return [vector(True) for _ in inputs]


async def scan(e):
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=encoder) as compute,
    ):
        await dup.cycle(e)
        if e.live:
            await asyncio.gather(*e.live.values())
    return compute


def test_catalog_coverage_global_isolation_and_pins(e):
    e.daemon = True
    files = setup(e)
    add(e, "next")
    put(e, pid="next")
    all_projects = lib.catalog_page(e)
    assert [x["id"] for x in all_projects["projects"]] == ["demo", "next"]
    demo, other = all_projects["projects"]
    assert demo["status"] == "READY" and other["status"] == "READY"
    assert "Use units" not in str(all_projects)
    assert "physics" not in str(other)
    coverage = {(x["agent"], x["category"]): x for x in demo["coverage"]}
    assert coverage["codex", "testing"]["skills"] == ["verify"]
    assert coverage["codex", "documentation"]["status"] == "GAP"
    assert coverage["kimi", "optimization"]["status"] == "COVERED"
    assert "client-only" not in str(other)
    entry = next(x for x in demo["items"] if x["name"] == "physics")
    assert lib.read(e, "demo", "codex", "testing", "physics", entry["digest"])[
        "instructions"
    ].endswith("physics.")
    with pytest.raises(ValueError):
        lib.read(e, "next", "codex", "testing", "physics", entry["digest"])
    files["physics"].write_text(files["physics"].read_text() + "changed")
    with pytest.raises(ValueError):
        lib.read(e, "demo", "codex", "testing", "physics", entry["digest"])
    files["physics"].unlink()
    files["physics"].symlink_to(files["verify"])
    assert lib.project(e, "demo")["status"] == "INVALID"
    assert lib.project(e, "next")["status"] == "READY"


def test_common_requires_separate_operator_pin_and_explicit_scope(e):
    e.daemon = True
    add(e, "next")
    common = skill(e, None, "reused")
    for pid in ("demo", "next"):
        d = e.root / "profile-skills/projects" / pid / "shared/reused"
        d.mkdir(mode=0o700, parents=True)
        pin = d / "COMMON.sha256"
        pin.write_text(hashlib.sha256(common.read_bytes()).hexdigest())
        pin.chmod(0o600)
        put(e, pid=pid, text='[skills]\nshared=["reused"]')
        p = profiles.stored(e, pid)[1]
        assert context.catalog(e, p).entries["reused"].origin == "common"
        assert context.catalog_path(e, p, "shared", "reused") == common
    pin.unlink()
    assert lib.project(e, "next")["status"] == "INVALID"
    assert lib.project(e, "demo")["status"] == "READY"
    common.write_text(common.read_text() + "different")
    assert lib.project(e, "demo")["status"] == "INVALID"


@run
async def test_mcp_one_call_exact_hybrid_ambiguity_and_cache(e):
    files = setup(e)
    e.cfg.local_order = True
    client = server.build(e)

    async def get(query):
        result = await client.call_tool(
            "project_skills", {"action": "get", "category": "testing", "query": query}
        )
        return result[1]

    async def pick(rows):
        assert not any(
            "worker-only" in r["text"] or "Use units" in r["text"] for r in rows
        )
        return [vector("physics" in r["text"] or r["task"] == "query") for r in rows]

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=pick) as call,
    ):
        exact = await get("geometry")
        assert (
            exact["mode"] == "EXACT"
            and exact["skill"]["instructions"] == files["geometry"].read_text()
        )
        assert "verify" in exact["skill"]["mandatory"] and not call.called
        result = await get("динамика объектов")
        assert result["mode"] == "NPU" and result["skill"]["name"] == "physics"
        again = await get("динамика объектов")
        assert again["mode"] == "CACHE" and call.await_count == 1
    with patch.object(local_order, "present", return_value=False):
        result = await get("fixture")
        assert (
            result["ambiguous"] and "skill" not in result and result["mode"] == "TEXT"
        )
        outside = await get("worker-only")
        assert "skill" not in outside and "worker-only" not in str(outside)
    assert not e.all()


@run
async def test_http_control_only_and_scoped_read(e):
    setup(e)
    url = "/api/skill-library"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_for(e)),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        for role in ["read", "control"]:
            c.cookies.clear()
            reg = (await c.post("/api/session", json={})).json()
            e.pair({"code": reg["code"], "role": role})
            data = {"action": "list", "project": "demo"}
            assert (await c.post(url, json=data)).status_code == 403
            c.headers["x-csrf"] = (await c.post("/api/session", json={})).json()[
                "csrf"
            ] or "invalid"
            response = await c.post(url, json=data)
            assert response.status_code == (200 if role == "control" else 403)
        items = response.json()["projects"][0]["items"]
        detail = next(i for i in items if i["name"] == "client-only")
        request = data | {
            "action": "read",
            "name": detail["name"],
            "digest": detail["digest"],
        }
        assert (await c.post(url, json=request | {"agent": "kimi"})).status_code == 409
        assert (
            (await c.post(url, json=request))
            .json()["instructions"]
            .endswith("client-only.")
        )
        assert (
            await c.post(url, json={"action": "configure", "enabled": True})
        ).json() == {"enabled": True}


@run
async def test_daily_bound_restart_metadata_only_and_visibility(e):
    async def inspect(cfg, folder, prompt, sid, execute):
        assert cfg._titles_only and not sid and cfg.task_timeout <= 90
        assert not any(
            word in prompt for word in ("PRIVATE_BODY", "next", "demo", "alpha", "beta")
        )
        assert len(json.loads(prompt.split("Data: ")[1])) == 2
        with pytest.raises(ValueError, match="metadata only"):
            await execute("pwd")
        return None, {"verdict": "SHARE_CANDIDATE", "reason": "SAME_PURPOSE"}, 50

    c, k, _, b = pair(e, inspect)
    calls = await scan(e)
    assert len(e.all()) == 1, dup.status(e)
    t = e.all()[0]
    assert t["status"] == "COMPLETED", t.get("reason")
    assert len(c.calls) == 1 and not k.calls and calls.await_count == 2
    assert workload_cost.source(t) == "SKILL_DUPLICATE_REVIEW"
    assert not t.get("approval") and not t.get("changed") and not t["paths"]
    assert "PRIVATE_BODY" not in str(t) and "Review expected" not in str(t)
    assert not dup.visible(e, "demo") and not dup.visible(e, "next")
    assert dup.visible(e, None)[0]["verdict"] == "SHARE_CANDIDATE"
    again = Engine(e.cfg, e.cwd)
    try:
        again.daemon = True
        configure(again, c, k)
        assert not (await scan(again)).called
        again.providers.save(dup.STATE, next_at=0, last_review=time.time() - 90000)
        await scan(again)
        assert len(c.calls) == 1 and len(again.all()) == 1
        b.write_text(b.read_text() + "changed")
        assert not dup.visible(again, None)
    finally:
        again.db.close()


@run
async def test_revoke_cross_project_before_send_and_local_only(e):
    c, k, _, _ = pair(e)
    e.cfg.allowed_projects["next"].providers = ["kimi"]
    await scan(e)
    assert dup.visible(e, None) and not e.all()
    e.cfg.allowed_projects["next"].providers = ["codex", "kimi"]
    e.providers.save(dup.STATE, next_at=0)
    with patch.object(e, "start"):
        await scan(e)
    assert len(e.all()) == 1
    t = e.all()[0]
    e.cfg.allowed_projects["next"].providers = ["kimi"]
    assert not dup.allowed(e, "demo", t["order_digest"])
    with pytest.raises(ValueError):
        dup.prompt(e, t)
    assert not c.calls and not k.calls


@run
async def test_disabled_no_npu_and_invalid_reply(e):
    c, k, _, _ = pair(e, cross=False)
    dup.configure(e, False)
    assert not (await scan(e)).called
    dup.configure(e, True)
    with patch.object(local_order, "present", return_value=False):
        await dup.cycle(e)
    assert not e.all() and dup.status(e)["state"] == "LOCAL"
    e.providers.save(dup.STATE, next_at=0)
    await scan(e)
    assert len(c.calls) == 1 and not k.calls
    assert e.all()[0]["status"] == "FAILED"
    assert not dup.visible(e, None)[0].get("verdict")


def test_access_and_coverage_respect_agent_grant(e):
    e.daemon = True
    setup(e)
    e.cfg.allowed_projects["demo"].providers = ["codex"]
    catalog = lib.project(e, "demo")
    assert {row["agent"] for row in catalog["coverage"]} == {"codex"}
    private = next(x for x in catalog["items"] if x["name"] == "worker-only")
    assert not private["agents"]
    with pytest.raises(ValueError):
        lib.read(e, "demo", "kimi", "testing", "worker-only", private["digest"])


@run
async def test_no_kimi_only_descriptions_in_codex(e):
    c, k = prepare(e)
    for name in ("alpha", "beta"):
        f = skill(e, "demo", name)
        dest = f.parents[2] / "kimi" / name
        dest.mkdir(parents=True)
        f.rename(dest / "SKILL.md")
    put(e, text='[skills]\nkimi=["alpha","beta"]')
    dup.configure(e, True)
    await scan(e)
    assert len(dup.visible(e, None)) == 1
    assert not e.all() and not c.calls and not k.calls


@run
async def test_grant_on_disk_revoked_after_reservation(e):
    pair(e)
    with patch.object(e, "start"):
        await scan(e)
    t = e.all()[0]
    assert dup.allowed(e, "demo", t["order_digest"])
    cfg = e.cfg.model_copy(deep=True)
    cfg.allowed_projects["next"].providers = ["kimi"]
    e.live_memory_config = True
    with patch("worker.policy.load", return_value=cfg):
        assert not dup.allowed(e, "demo", t["order_digest"])
        with pytest.raises(ValueError):
            dup.prompt(e, t)
        assert not dup.visible(e, None)


@run
async def test_search_rejects_replaced_catalog_after_embedding(e):
    paths = setup(e)
    e.cfg.local_order = True

    async def replaced(rows):
        f = paths["physics"]
        f.write_text(f.read_text() + "replacement")
        return await encoder(rows)

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=replaced),
        pytest.raises(ValueError, match="catalog changed"),
    ):
        await lib.search(
            e, "demo", "codex", "testing", "fixture", client=True, fetch=True
        )


def test_eligible_pair_survives_truncation_and_local_digest_copies():
    rows = [
        ([str(i), "test", f"{i:064x}", "shared", "pin"], [1.0, 0.0]) for i in range(24)
    ]
    rows[-1][1][:] = [0.90, 0.43589]
    eligible = frozenset(tuple(x[0]) for x in rows[-2:])
    duplicate = ["other", *rows[-1][0][1:]]
    matches = dup.compare([(duplicate, [1.0, 0.0]), *rows], eligible=eligible)
    assert len(matches) == dup.MAX_PAIRS
    assert matches[0]["a"] == rows[-2][0] and matches[0]["b"] == rows[-1][0]


@run
async def test_history_visible_after_rotation_daily_budget_and_revalidation(e):
    async def ok(*args):
        return None, {"verdict": "KEEP_SEPARATE", "reason": "DIFFERENT_PURPOSE"}, 50

    c, _, _a, b = pair(e, ok)
    await scan(e)
    e.providers.save(dup.STATE, pairs=[], next_at=0)
    assert dup.visible(e, None)[0]["verdict"] == "KEEP_SEPARATE"
    assert not dup.visible(e, "demo")
    b.write_text(b.read_text() + "different version")
    assert not dup.visible(e, None)
    await scan(e)
    assert len(c.calls) == 1
    assert dup.visible(e, None)[0]["status"] == "LOCAL"
    e.providers.save(dup.STATE, next_at=0, last_review=time.time() - 90000)
    await scan(e)
    assert len(c.calls) == 2
    assert len(dup.visible(e, None)) == 1


@run
async def test_exact_copies_do_not_consume_review_budget(e):
    c, _, _a, b = pair(e)
    b.unlink()
    skill(e, "next", "alpha", "Verify project test behavior")
    put(e, pid="next", version=1, text='[skills]\nshared=["alpha"]')
    with patch.object(local_order, "present", return_value=False):
        await dup.cycle(e)
    assert dup.visible(e, None)[0]["method"] == "EXACT"
    assert not c.calls and not e.all()


@run
async def test_reserve_does_not_hide_other_projects_and_type_sources(e):
    pair(e)
    high = [f"a{i}" for i in range(8)]
    for name in high:
        skill(e, "demo", name)
    d = skill(e, "demo", "typed")
    target = e.root / "profile-skills/types/generic/shared/typed"
    target.mkdir(parents=True)
    d.rename(target / "SKILL.md")
    put(
        e,
        version=1,
        text="quota_reserve_percent=80\n[skills]\nshared="
        + json.dumps([*high, "typed"]),
    )
    put(e, pid="next", version=1, text='[skills]\nshared=["beta","typed"]')
    with (
        patch.object(e.providers, "quota", return_value=(60, [])),
        patch.object(e, "start"),
    ):
        await scan(e)
    assert len(e.all()) == 1
    assert e.all()[0]["project"] == "next"
    row = dup.visible(e, "next")[0]
    assert {x["name"] for x in row["sources"]} == {"typed", "beta"}


@run
async def test_no_cloud_on_npu_failure(e):
    pair(e)
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=TimeoutError) as compute,
    ):
        await dup.cycle(e)
    assert compute.await_count == 1 and not e.all()
    assert dup.status(e)["state"] == "LOCAL"
