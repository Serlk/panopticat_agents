import os
from unittest.mock import patch

import httpx
import pytest

from worker import center, desktop_only

from .test_system import e as e  # noqa: PLC0414
from .test_system import run


def client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=center.ORIGIN,
        headers={"origin": center.ORIGIN},
    )


@run
async def test_native_gate(e):
    front = e.cwd / "dist"
    (front / "assets").mkdir(parents=True)
    (front / "index.html").write_text("private-entry")
    (front / "assets/a.js").write_text("app")
    with patch.dict(os.environ, PANOPTICAT_DESKTOP_ONLY="1"):
        app = center.app_for(e, front)
    with pytest.raises(ValueError):
        e.pair({"code": "", "role": "control"})
    async with client(app) as c:
        assert (await c.get("/health")).json() == {"ok": True}
        assert (await c.get("/")).text == desktop_only.LANDING
        assert (await c.head("/")).status_code == 403
        assert (await c.post("/api/session", json={})).status_code == 403
        assert not c.cookies
        auth = e.desktop_session.__self__
        legacy = auth.new()
        auth.pair({"role": "control", "code": auth.sessions[legacy]["code"]})
        c.cookies.set(center.COOKIE, legacy, path="/api")
        token = e.desktop_session()["cookie"]
        for path in (
            "/api/events",
            "/api/monitor",
            desktop_only.BOOT,
            "/index.html",
            "/assets/a.js",
            "/%61pi/monitor",
        ):
            r = await c.get(path)
            assert r.status_code == 403 and r.headers["cache-control"] == "no-store"
        c.cookies.set(center.COOKIE, token, path="/api")
        assert (await c.get("/")).text == desktop_only.LANDING
        assert (
            await c.get(desktop_only.BOOT, headers={"origin": "http://evil"})
        ).status_code == 403
        js = await c.get(desktop_only.BOOT)
        assert js.status_code == 200 and token not in js.text
        assert (
            "HttpOnly" in js.headers["set-cookie"]
            and "SameSite=strict" in js.headers["set-cookie"]
        )
        assert c.cookies[desktop_only.SHELL] != token
        assert (await c.head("/")).is_success
        assert (await c.get("/")).text == "private-entry"
        assert (await c.get("/assets/a.js")).text == "app"
        assert (await c.post("/api/session", json={})).json()["role"] == "control"
        assert (await c.get("/api/monitor")).status_code == 200
        assert (
            await c.post("/api/control", json={"action": "paused", "value": True})
        ).status_code == 403
        c.cookies.delete(center.COOKIE)
        assert (await c.get("/api/monitor")).status_code == 403
        assert (await c.post("/api/session", json={})).status_code == 403
        c.cookies.set(center.COOKIE, token, path="/api")
        generation = e.desktop_generation()
        auth.sessions[token]["expires"] = 0
        assert (await c.get("/assets/a.js")).status_code == 403
        assert (await c.post("/api/session", json={})).status_code == 403
        fresh = e.desktop_session()["cookie"]
        assert fresh != token and generation != e.desktop_generation()
        generation = e.desktop_generation()
        c.cookies.set(center.COOKIE, fresh, path="/api")
        assert (await c.post("/api/control", json={"action": "logout"})).is_success
        assert generation != e.desktop_generation()
        assert (await c.get(desktop_only.BOOT)).status_code == 403
        assert (await c.get("/")).text == desktop_only.LANDING


@run
async def test_legacy_pair(e):
    with patch.dict(os.environ, PANOPTICAT_DESKTOP_ONLY="0"):
        app = center.app_for(e)
    async with client(app) as c:
        reg = await c.post("/api/session", json={})
        assert (
            "Path=/api" in reg.headers["set-cookie"]
            and "HttpOnly" in reg.headers["set-cookie"]
        )
        args = {"code": reg.json()["code"], "role": "read"}
        assert e.pair(args)
        with pytest.raises(ValueError):
            e.pair(args)
        assert (await c.post("/api/session", json={})).json() == {
            "role": "read",
            "code": "",
            "csrf": None,
        }
        auth = e.desktop_session.__self__
        key = auth.new()
        auth.sessions[key]["expires"] = 0
        with pytest.raises(ValueError):
            e.pair({"code": auth.sessions[key]["code"], "role": "control"})
        for _ in range(63):
            auth.new()
        c.cookies.clear()
        assert (await c.post("/api/session", json={})).status_code == 429
    with patch.dict(os.environ, PANOPTICAT_DESKTOP_ONLY="typo"):
        assert desktop_only.enabled()
