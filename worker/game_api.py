"""GET only. No path, command, admission or review controls are accepted."""

import asyncio

from fastapi import HTTPException, Request, Response

from . import game_map as game
from .game_activity import project


def flag(e):
    try:
        pair = game.binding(e)
        if not pair:
            return None
        # No game file is opened until the selected project's own GET.
        return "ok"
    except game.INVALID:
        return "invalid"


def mount(app, e, auth, config):
    slot = asyncio.Semaphore(1)

    async def bound(r, revision=None):
        auth.check(r)
        config()
        try:
            binding = game.binding(e)
            if not binding:
                raise HTTPException(404)
            root, b = binding
            if revision is not None and revision != b["revision"]:
                raise HTTPException(409, "revision_mismatch")
            status, m = await asyncio.to_thread(game.current, root, b)
            if status != "ok":
                raise HTTPException(409, status)
            return root, b, m
        except game.INVALID:
            raise HTTPException(409, "invalid binding") from None

    @app.get("/api/vehicledemo")
    async def overview(r: Request):
        root, b, m = await bound(r)
        try:
            data = await asyncio.to_thread(game.snapshot, root, b)
            return data | project(e, m)
        except game.INVALID:
            raise HTTPException(409, "invalid") from None

    @app.get("/api/vehicledemo/document/{key}")
    async def document(key: str, revision: str, r: Request):
        root, b, _ = await bound(r, revision)
        if key not in game.DOCS:
            raise HTTPException(404)
        status, raw = await asyncio.to_thread(game.check, root, b, key)
        if status != "ok":
            raise HTTPException(409, status)
        return {
            "text": game.document(raw),
            "path": game.DOCS[key],
            "revision": revision,
        }

    def bundle(root, b, requested):
        result = None
        for key in game.ASSETS:
            status, raw = game.check(root, b, key)
            if status != "ok":
                raise HTTPException(409, key + " " + status)
            if key == requested:
                result = raw
            del raw
        if game.current(root, b)[0] != "ok":
            raise HTTPException(409, "revision_mismatch")
        return result

    @app.get("/api/vehicledemo/asset/{key}")
    async def asset(key: str, revision: str, r: Request):
        root, b, _ = await bound(r, revision)
        if key not in game.ASSETS or b"%" in r.scope.get("raw_path", b""):
            raise HTTPException(404)

        # Keep the capacity reservation until the response has drained to the client.
        class Asset(Response):
            async def __call__(self, scope, receive, send):
                async with slot:
                    try:
                        raw = await asyncio.to_thread(bundle, root, b, key)
                        response = Response(
                            raw,
                            media_type="model/gltf-binary"
                            if key == "model"
                            else "image/png",
                        )
                    except HTTPException as error:
                        response = Response(status_code=error.status_code)
                    except game.INVALID:
                        response = Response(status_code=409)
                    await response(scope, receive, send)

        return Asset()
