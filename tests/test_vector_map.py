import json
import math
import struct
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI

from worker import atlas, local_order, memory
from worker import vector_map as vm
from worker.center import ORIGIN, Access

from .test_atlas import setup
from .test_file_view import commit
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def angle(t):
    return (math.cos(t), math.sin(t), *([0.0] * 254))


def test_geometry_and_degenerate_cases():
    records = [({"line": i}, angle(t)) for i, t in enumerate((0, 0.1, 1, 2, 4, 5))]
    points, coverage = vm.project(records, angle(0.08))
    assert coverage == 1 and points[-1]["neighbors"][0]["index"] == 1
    assert points[0]["neighbors"][0]["cosine"] == round(math.cos(0.1), 5)
    assert math.dist(
        (points[0]["x"], points[0]["y"]), (points[3]["x"], points[3]["y"])
    ) == pytest.approx(math.dist(records[0][1], records[3][1]), abs=1e-5)
    assert vm.project([]) == ([], 0)
    pts, coverage = vm.project(records[:1] * 4)
    assert coverage == 0 and all(p["x"] == p["y"] == 0 for p in pts)
    assert vm.project(records, angle(0.08)) == (points, 1)


@host
@run
async def test_scoped_projection(e):
    setup(e)
    assert (await vm.view(e, "demo", ""))["status"] == "PENDING"
    await atlas.refresh(e, "demo")
    assert not (await vm.view(e, "demo", ""))["points"]
    e.db.execute("UPDATE rag_units SET vector=?", (struct.pack("<256f", *angle(2)),))
    with e.transaction():
        e.db.executemany(
            "INSERT INTO rag_units VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                (
                    "demo",
                    f"unit{i:04d}.py",
                    0,
                    "code",
                    1,
                    1,
                    "f",
                    "[]",
                    "[]",
                    "fake",
                    struct.pack("<256f", *angle(0 if i == 999 else 1)),
                )
                for i in range(1000)
            ),
        )
        e.db.execute(
            "INSERT INTO rag_units VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                "other",
                "forbidden.py",
                0,
                "code",
                1,
                1,
                "f",
                "[]",
                "[]",
                "private",
                struct.pack("<256f", *angle(0)),
            ),
        )
    with patch.object(memory, "embed", side_effect=AssertionError):
        report = await vm.view(e, "demo", "")
    assert report["encoded"] > 1000 and len(report["points"]) == vm.SAMPLE
    assert "vector" not in json.dumps(report)
    with patch.object(local_order, "present", return_value=False):
        assert (await vm.view(e, "demo", "unavailable"))["status"] == "OFFLINE"
    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(
            memory, "embed", return_value=[struct.pack("<256f", *angle(0))]
        ) as embed,
    ):
        result = await vm.view(e, "demo", "needle")
        assert "needle" not in json.dumps(result) and "forbidden" not in json.dumps(
            result
        )
        assert len(result["points"]) == vm.SAMPLE + 1
        query = result["points"][-1]
        assert result["points"][query["neighbors"][0]["index"]]["path"] == "unit0999.py"
        embed.assert_awaited_once()
    (e.cwd / "app.py").write_text("new")
    commit(e.cwd)
    assert (await vm.view(e, "demo", ""))["status"] == "PENDING"


@host
@run
async def test_control_and_revoke(e):
    setup(e)
    await atlas.refresh(e, "demo")
    auth = Access()
    app = FastAPI()
    vm.mount(app, e, auth, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN
    ) as client:
        url = "/api/vector-map/demo"
        assert (await client.post(url, json={})).status_code == 401
        for role in ["read", "control"]:
            cookie = auth.new()
            auth.pair({"code": auth.sessions[cookie]["code"], "role": role})
            client.cookies.set("pc_session", cookie)
            assert (await client.post(url, json={})).status_code == 403
            headers = {"X-CSRF": auth.sessions[cookie]["csrf"]}
            assert (await client.post(url, json={}, headers=headers)).status_code == (
                200 if role == "control" else 403
            )
        assert (
            await client.post(url, json={"path": "x"}, headers=headers)
        ).status_code == 422
        assert (
            await client.post("/api/vector-map/foreign", json={}, headers=headers)
        ).status_code == 409
    e.db.execute("UPDATE rag_units SET vector=?", (struct.pack("<256f", *angle(0)),))

    async def revoke(rows):
        e.cfg.allowed_projects["demo"].exclude = ["app.py"]
        return [struct.pack("<256f", *angle(0))]

    with (
        patch.object(local_order, "present", return_value=True),
        patch.object(memory, "embed", revoke),
        pytest.raises(ValueError),
    ):
        await vm.view(e, "demo", "safe")
    assert not e.mapping
