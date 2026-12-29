"""Restrict the existing loopback UI to sessions minted via the desktop UDS."""

import os
import secrets
import time

from fastapi.responses import HTMLResponse, Response

BOOT = "/api/desktop-bootstrap.js"
SHELL = "pc_shell"
# Native sessions use Path=/api. The public page has no app code or state.
LANDING = """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Panopticat</title><script defer src="/api/desktop-bootstrap.js"></script>
<body>Веб-вход отключён. Откройте приложение Panopticat.</body></html>"""
# A failed cookie write must never cause a reload loop.
START = """fetch('/', {method:'HEAD',cache:'no-store'}).then(r=>{
  if (r.ok) location.reload()
}).catch(()=>{})"""


def enabled():
    # An unrecognized value must not silently enable browser pairing.
    return os.environ.get("PANOPTICAT_DESKTOP_ONLY", "0") != "0"


def deny_pair(_):
    raise ValueError("browser pairing disabled")


def matches(value, expected):
    return bool(
        expected and value.isascii() and secrets.compare_digest(value, expected)
    )


def guard(request, auth, cookie):
    """Return a terminal response, or None to continue normal authorization."""
    path = request.scope["path"]
    read = request.method in ("GET", "HEAD")
    if read and path == "/health":
        return None
    token = auth.desktop_cookie
    entry = auth.sessions.get(token, {})
    valid = entry.get("role") == "control" and entry["expires"] > time.time()
    if path.startswith("/api/"):
        if not valid or not matches(request.cookies.get(cookie, ""), token):
            return Response(status_code=403)
        if path != BOOT:
            return None
        if request.method != "GET":
            return Response(status_code=405)
        if "shell" not in entry:
            entry["shell"] = secrets.token_urlsafe(32)
        response = Response(START, media_type="application/javascript")
        response.set_cookie(
            SHELL, entry["shell"], path="/", httponly=True, samesite="strict"
        )
        return response
    if read and (path == "/" or path.startswith("/assets/")):
        if valid and matches(request.cookies.get(SHELL, ""), entry.get("shell")):
            return None
        if path == "/" and request.method == "GET":
            return HTMLResponse(LANDING)
    return Response(status_code=403)
