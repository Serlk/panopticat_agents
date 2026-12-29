"""Synthetic fixture only. No game files, model calls, user registry or decision writers."""

import json
import struct
import zlib

import httpx
import pytest

from worker import game_activity as activity
from worker import game_map as g
from worker.center import ORIGIN, app_for
from worker.observe import record
from worker.usage import codex_usage

from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def fixture_map():
    return {
        "schema": 1,
        "project": "vehicledemo",
        "views": dict(g.VIEWS),
        "preview_images": list(g.IMAGES.values()),
        "skills": {"vehicledemo-test": ["native/a.cpp"]},
        "subsystems": {
            "rail": {
                "skill": "vehicledemo-test",
                "paths": ["native/a.cpp"],
                "depends_on": [],
            }
        },
        "pilot": {
            "smoke": {
                "subsystem": "rail",
                "depends_on": [],
                "evidence": "docs/check.md",
            }
        },
    }


def write(root, name, raw):
    f = root / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(raw)
    return g.digest(raw)


def setup(e, **opt):
    e.cfg.allowed_projects.clear()
    d = write(e.cwd, g.MAP, json.dumps(fixture_map()).encode())
    return g.register(e, e.cwd, d, **opt)


@pytest.mark.parametrize(
    "bad",
    [
        "version",
        "foreign",
        "absolute",
        "parent",
        "unknown",
        "cycle",
        "pilot",
        "uri",
        "images",
        "scheme",
    ],
)
def test_bad_map(bad):
    m = fixture_map()
    s = m["subsystems"]["rail"]
    if bad == "version":
        m["schema"] = 2
    if bad == "foreign":
        m["project"] = "other"
    if bad == "absolute":
        s["paths"] = ["/tmp/file"]
    if bad == "parent":
        s["paths"] = ["game/../private"]
    if bad == "unknown":
        s["depends_on"] = ["extra"]
    if bad == "cycle":
        s["depends_on"] = ["rail"]
    if bad == "pilot":
        m["pilot"]["smoke"]["depends_on"] = ["smoke"]
    if bad == "uri":
        m["views"]["preview"] = "other.glb"
    if bad == "images":
        m["preview_images"].pop()
    if bad == "scheme":
        m["skills"]["vehicledemo-test"] = ["game/%2e%2e/x"]
    with pytest.raises(ValueError):
        g.parse(json.dumps(m).encode())


def test_link(e):
    (e.cwd / "native").symlink_to(e.cwd.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        setup(e)


def test_wrong_owner(e):
    with pytest.raises(ValueError):
        g.register(e, e.cwd, "x")
    e.cfg.allowed_projects.clear()
    write(e.cwd, g.MAP, json.dumps(fixture_map()).encode())
    with pytest.raises(ValueError):
        g.register(e, e.cwd, "0" * 64)
    assert not g.binding(e)


def test_registered_snapshot(e):
    before = e.register(e.cwd, watch=True)
    setup(e, documents=True, preview=True)
    assert not e.cfg.allowed_projects and before.startswith("watch-")
    assert g.binding(e)[0] == e.cwd
    data = g.snapshot(*g.binding(e))
    assert data["status"] == "ok" and len(data["map"]["views"]) == 12
    assert data["files"]["architecture"]["status"] == "missing"
    assert data["files"]["paint"]["status"] == "missing"
    assert not activity.project(e, data["map"])["runs"]
    (e.cwd / g.MAP).write_text("{}")
    assert g.current(*g.binding(e))[0] == "revision_mismatch"
    (e.cwd / g.MAP).unlink()
    assert g.current(*g.binding(e))[0] == "missing"
    (e.cwd / g.MAP).symlink_to(e.cwd / "app.py")
    assert g.current(*g.binding(e))[0] == "invalid"


def test_binding_identity(e):
    setup(e)
    e.db.execute("UPDATE game_binding SET repo='another'")
    with pytest.raises(ValueError):
        g.binding(e)


def image():
    def chunk(name, payload):
        return (
            struct.pack(">I", len(payload))
            + name
            + payload
            + struct.pack(">I", zlib.crc32(name + payload))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00" * 4))
        + chunk(b"IEND", b"")
    )


def model(uri=None, external=False):
    m = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 104}],
        "images": [{"uri": v, "mimeType": "image/png"} for v in g.IMAGES.values()],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "textures": [{"source": i} for i in range(3)],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [{}],
        "accessors": [
            {
                "bufferView": i,
                "componentType": 5126 if i != 3 else 5123,
                "count": 3,
                "type": v,
            }
            for i, v in enumerate(["VEC3", "VEC3", "VEC2", "SCALAR"])
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off, "byteLength": n}
            for off, n in ((0, 36), (36, 36), (72, 24), (96, 6))
        ],
    }
    if uri:
        m["images"][0]["uri"] = uri
    if external:
        m["buffers"][0]["uri"] = "other.bin"
    data = json.dumps(m).encode()
    data += b" " * (-len(data) % 4)
    return (
        struct.pack("<4sIIII", b"glTF", 2, 132 + len(data), len(data), 0x4E4F534A)
        + data
        + struct.pack("<II", 104, 0x004E4942)
        + bytes(104)
    )


@pytest.mark.parametrize(
    "uri",
    [
        "https://invalid.example/a.png",
        "file:///tmp/x",
        "%2e%2e%2fother.png",
        "..\\other",
        "other.png",
        "data:image/png,xx",
    ],
)
def test_untrusted_glb(uri):
    with pytest.raises(ValueError):
        g.glb(model(uri))
    with pytest.raises(ValueError):
        g.glb(model(external=True))
    with pytest.raises(ValueError):
        g.glb(model()[:-1])
    with pytest.raises(ValueError):
        g.png(image()[:-1])


@run
async def test_game_http(e):
    for k, path in g.ASSETS.items():
        write(e.cwd, path, model() if k == "model" else image())
    write(e.cwd, g.DOCS["gameplay"], b"<img onerror=alert(1)>\n```sh\nnever_run\n```")
    rev = setup(e, preview=True, documents=True)
    app = app_for(e)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
    ) as c:
        api = "/api/vehicledemo"
        assert (await c.get(api)).status_code == 401
        code = (await c.post("/api/session", json={})).json()["code"]
        e.pair({"code": code, "role": "read"})
        info = (await c.get(api)).json()
        assert info["files"]["model"]["status"] == "ok"
        suffix = "?revision=" + rev
        assert (await c.get(api + "/asset/model" + suffix)).content == model()
        assert (await c.get(api + "/asset/paint" + suffix)).content == image()
        assert (await c.get(api + "/asset/%70aint" + suffix)).status_code == 404
        assert (await c.get(api + "/asset/model?revision=bad")).status_code == 409
        doc = await c.get(api + "/document/gameplay" + suffix)
        assert (
            doc.headers["content-type"] == "application/json"
            and "never_run" not in doc.text
        )
        assert (await c.get(api + "/document/other" + suffix)).status_code == 404
        assert (await c.post(api, json={})).status_code == 405
        (e.cwd / g.ASSETS["orm"]).unlink()
        assert (await c.get(api + "/asset/model" + suffix)).status_code == 409
        assert (await c.get(api)).json()["files"]["orm"]["status"] == "missing"
        (e.cwd / g.MAP).write_text("bad")
        assert (await c.get(api)).status_code == 409
        assert (await c.get("/api/monitor")).status_code == 200


def event(seq, kind="RUN_OBSERVED", task="a", rev="a", agent="kimi", **kw):
    return {
        "event_type": kind,
        "timestamp": seq + 10,
        "source": "orchestrator",
        "agent_id": agent + "-fixture",
        "project_id": "vehicledemo",
        "schema_version": 1,
        "task_id": task,
        "sanitized_payload": {
            "fixture": True,
            "seq": seq,
            "provider": agent,
            "run_id": "fixture-" + task,
            "subsystem": "rail",
            "started": 10,
            "state": "RUNNING",
            "revision": rev * 64,
            "depends_on": [],
            **kw,
        },
    }


def test_parallel_and_fallback():
    first = event(1)
    second = event(2, task="b", started=11)
    running = activity.observed([first, second, first], fixture_map())
    assert len(running) == 2
    assert max(r["start"] for r in running) == 11 and all(
        r["state"] == "RUNNING" for r in running
    )
    handoff = event(3, state="HANDED_OFF")
    fallback = event(
        4, agent="codex", run_id="codex-attempt", started=14, fallback=True
    )
    activated = event(
        5,
        "SKILL_ACTIVATED",
        agent="codex",
        run_id="codex-attempt",
        skill="vehicledemo-test",
    )
    rows = activity.observed(
        [first, second, handoff, fallback, activated], fixture_map()
    )
    assert [r["state"] for r in rows] == ["HANDED_OFF", "RUNNING", "RUNNING"]
    assert rows[-1]["fallback"] and rows[-1]["skills"] == ["vehicledemo-test"]
    assert not rows[0]["skills"]


def test_review_idempotence_and_late_result():
    pending = event(1, state="REVIEW_PENDING")
    passed = event(2, "RESULT_TESTED", test_id="check1", exit=0)
    accepted = event(
        3, "RESULT_REVIEWED", test_id="check1", authority="codex", decision="APPROVED"
    )
    log = [pending, passed, accepted, passed, accepted]
    result = lambda: activity.observed(log, fixture_map())[0]
    assert result()["decision"] == "APPROVED"
    log.append(event(4, rev="b", state="REVIEW_PENDING"))
    log.extend(
        [
            pending,
            accepted,
            event(
                5,
                "RESULT_REVIEWED",
                test_id="check1",
                authority="codex",
                decision="APPROVED",
            ),
        ]
    )
    assert (
        result()["decision"] is None
        and result()["state"] == "REVIEW_PENDING"
        and result()["revision"] == "b" * 64
    )
    assert (
        activity.observed([event(1, state="APPROVED")], fixture_map())[0]["state"]
        == "REVIEW_UNVERIFIED"
    )
    assert not activity.observed(
        [
            event(1) | {"agent_id": None},
            event(1, subsystem="other"),
            event(1, run_id=None),
            event(1) | {"source": "kimi"},
        ],
        fixture_map(),
    )


def test_usage(e):
    e.register(e.cwd, "demo")
    assert codex_usage(e)["input_tokens"] is None
    for i in range(2):
        fields = {"session": "fixture", "turn": str(i)}
        record(e, e.cwd, fields | {"kind": "turn.started"})
        usage = (
            {"input_tokens": 120, "cached_input_tokens": 70, "output_tokens": 0}
            if not i
            else {}
        )
        for _ in range(2):
            record(e, e.cwd, fields | {"kind": "turn.completed", **usage})
    for i in range(130):
        e.emit("TOOL_STARTED", source="codex")
    e.emit("TURN_COMPLETED", source="worker", payload={"input_tokens": 2000})
    assert codex_usage(e) == {
        "turns": 2,
        "completed": 2,
        "tools": 130,
        "partial_attempts": 0,
        "measured": 1,
        "input_tokens": 120,
        "cached_input_tokens": 70,
        "output_tokens": 0,
    }


def test_real_gate_projection_uses_job_revision(e):
    m = fixture_map()
    rev = "d" * 64
    row = {
        "task_id": "fixture-task",
        "project": g.PID,
        "owner": "kimi",
        "status": "APPROVED",
        "module": "rail",
        "history": [],
        "depends_on": [],
        "updated": 50,
        "result_revision": rev,
        "tested": rev,
        "reviewed": rev,
        "approval": rev,
        "tests": [{"revision": rev, "exit": 0, "at": 30}],
    }
    assert activity.job(row, m)["decision"] == "APPROVED"
    row["tests"][0]["revision"] = "e" * 64
    assert activity.job(row, m)["state"] == "REVIEW_UNVERIFIED"
    setup(e)
    row["status"] = "REVIEW_PENDING"
    e.db.execute(
        "INSERT INTO jobs VALUES(?,?,?)", (row["task_id"], g.PID, json.dumps(row))
    )
    ev = event(1, task=row["task_id"])
    e.emit(
        ev["event_type"],
        row,
        source="orchestrator",
        agent=ev["agent_id"],
        payload=ev["sanitized_payload"],
    )
    runs = activity.project(e, m)["runs"]
    assert len(runs) == 1 and runs[0]["revision"] == rev and runs[0]["decision"] is None


def test_preview_disabled_and_tamper(e):
    setup(e)
    data = g.snapshot(*g.binding(e))
    assert data["files"]["model"]["status"] == "not_permitted"
    write(e.cwd, g.ASSETS["model"], model())
    setup(e, preview=True)
    (e.cwd / g.ASSETS["model"]).write_bytes(model("other.png"))
    assert g.check(*g.binding(e), "model") == ("revision_mismatch", None)


def test_same_version_required_on_both_graphs():
    m = fixture_map()
    m["pilot"]["smoke"]["subsystem"] = "other"
    with pytest.raises(ValueError):
        g.parse(json.dumps(m).encode())
    m = fixture_map()
    m["subsystems"]["rail"]["skill"] = "unregistered"
    with pytest.raises(ValueError):
        g.parse(json.dumps(m).encode())
