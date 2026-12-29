"""Operator-run Linux Unix socket bridge. No public listener or user commands."""

import asyncio
import json
import os
import socket
import stat
import struct
import sys
import time
import uuid
from pathlib import Path

from . import strata, strata_fence, strata_lease, strata_mode
from .policy import require
from .store import bounded_writer

ROLES = ("laptop", "node")
FIELDS = {"v", "role", "node", "operation", "target", "action", "ticket", "nonce"}


def validate(req, role, node):
    require(
        isinstance(req, dict)
        and set(req) == FIELDS
        and type(req["v"]) is int
        and req["v"] == 2
        and req["role"] == role
        and req["node"] == node
        and req["target"] in strata_mode.ACTIONS
        and all(strata_fence.valid(req[k]) for k in ("nonce", "operation", "node"))
        and (
            req["ticket"] is None
            if req["action"] == "offer"
            else strata_fence.valid(req["ticket"])
        ),
        "invalid request",
    )


def private(path):
    parent = path.parent
    info = parent.lstat()
    require(
        parent.resolve() == parent
        and stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and not info.st_mode & 0o077,
        "private directory required",
    )


def check_peer(w):
    cred = w.get_extra_info("socket").getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, 12
    )
    require(struct.unpack("3i", cred)[1] == os.getuid(), "wrong peer")


async def rpc(path, role, node, op, target, action, ticket):
    req = {
        "v": 2,
        "role": role,
        "node": node,
        "operation": op,
        "target": target,
        "action": action,
        "ticket": ticket,
        "nonce": uuid.uuid4().hex,
    }
    validate(req, role, node)
    private(path)
    st = path.lstat()
    require(
        stat.S_ISSOCK(st.st_mode)
        and st.st_uid == os.getuid()
        and not st.st_mode & 0o077,
        "private socket required",
    )
    # Include two sequential acknowledgements and both abort tombstones.
    deadline = (
        {"offer": 8, "hold": 70, "switch": 205}.get(action, 40)
        if role == "coordinator"
        else 15
    )
    async with asyncio.timeout(deadline):
        r, w = await asyncio.open_unix_connection(path, limit=1024)
        try:
            check_peer(w)
            w.write(json.dumps(req).encode() + b"\n")
            await w.drain()
            reply = strata.parse(await r.readline())
            if (
                role == "coordinator"
                and action == "hold"
                and reply == req | {"ok": False, "not_acquired": True}
            ):
                raise strata_fence.NotAcquired("busy")
            require(
                isinstance(reply, dict) and reply.get("ok") is True, "bridge refused"
            )
            if action == "offer":
                require(strata_fence.valid(reply.get("ticket")), "invalid ticket")
                req["ticket"] = reply["ticket"]
            require(reply == req | {"ok": True}, "uncorrelated reply")
            return req["ticket"]
        finally:
            w.close()


class Participant:
    def __init__(self, store, role):
        cfg = store.cfg.strata
        require(
            role in ROLES
            and cfg.admission_bridge
            and cfg.enabled
            and strata_fence.valid(cfg.fence_node_id),
            "participant disabled",
        )
        self.role, self.node, self.store = role, cfg.fence_node_id, store

    async def perform(self, req):
        validate(req, self.role, self.node)
        action = req["action"]
        store = self.store
        key = tuple(req[k] for k in ("ticket", "operation", "target", "node", "role"))
        async with bounded_writer(store):
            old = store.db.execute(
                "SELECT * FROM gpu_barrier WHERE ticket=?", key[:1]
            ).fetchone()
            require(not old or tuple(old)[:5] == key, "wrong owner")
            if action == "release":
                store.db.execute(
                    "INSERT INTO gpu_barrier VALUES(?,?,?,?,?,1) ON CONFLICT(ticket) DO UPDATE SET released=1",
                    key,
                )
            else:
                require(
                    action in ("hold", "check") and not strata_lease.blocked(store),
                    "inference busy",
                )
                if not old and action == "hold":
                    store.db.execute("INSERT INTO gpu_barrier VALUES(?,?,?,?,?,0)", key)
                else:
                    require(old and not old["released"], "missing reservation")
        return req["ticket"]


class Coordinator:
    role = "coordinator"

    def __init__(self, gate, laptop, node):
        self.gate = gate
        self.node = gate.status(uuid.uuid4().hex)["node"]
        require(laptop != node, "two participants required")
        self.paths = {"laptop": laptop, "node": node}

    async def perform(self, req):
        validate(req, self.role, self.node)
        action = req["action"]
        if action == "offer":
            ticket = strata_fence.generation(self.gate.status(req["nonce"]), self.node)
            require(ticket, "busy")
            return ticket
        op, target, ticket = req["operation"], req["target"], req["ticket"]

        def transition(step):
            self.gate.reserve(self.node, ticket, op, target, step)

        require(action in ("hold", "check", "switch", "release"), "invalid operation")
        transition({"release": "releasing", "switch": "check"}.get(action, action))

        async def both(step):
            for role, path in self.paths.items():
                await rpc(path, role, self.node, op, target, step, ticket)

        try:
            await both("check" if action == "switch" else action)
        except (OSError, ValueError, TimeoutError, strata.Failure):
            if action != "hold":
                raise
            # A losing requester may cancel only before durable start. Late hold
            # deliveries cannot resurrect a participant after both tombstones.
            transition("abort")
            await both("release")
            transition("release")
            raise strata_fence.NotAcquired("aborted") from None
        if action == "switch":
            snapshot = await strata_mode.command("status")
            require(
                snapshot["game"] is False
                and snapshot["active"] == snapshot["queued"] == 0,
                "busy",
            )
            transition("start")
            await strata_mode.command(target)
            transition("finish")
        elif action == "release":
            transition("release")
        else:
            transition("check")
        return ticket


async def listen(path, service):
    private(path)
    require(not path.exists() and not path.is_symlink(), "socket exists")

    async def accept(r, w):
        try:
            check_peer(w)
            async with asyncio.timeout(3):
                req = strata.parse(await r.readline())
            try:
                ticket = await service.perform(req)
                result = req | {"ticket": ticket, "ok": True}
            except strata_fence.NotAcquired:
                result = req | {"ok": False, "not_acquired": True}
            w.write(json.dumps(result).encode() + b"\n")
            await w.drain()
        except Exception:  # noqa: BLE001, S110 - no diagnostic data on the wire
            pass
        finally:
            w.close()

    # Pre-bind without replacing an existing socket, even for simultaneous startups.
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.bind(os.fspath(path))
        path.chmod(0o600)
        return await asyncio.start_unix_server(accept, sock=sock, limit=1024)
    except BaseException:
        sock.close()
        raise


async def stopped():
    state = await strata_mode.command("status")
    require(
        state["mode"] == "gaming"
        and state["manual"]
        and not state["game"]
        and not state["loaded"]
        and state["service"] == "inactive"
        and state["active"] == state["queued"] == 0,
        "confirm node shutdown first",
    )


async def reconcile(service, operation):
    """Private node CLI only, after stopping the coordinator and draining deliveries."""
    gate = service.gate
    require(strata_fence.valid(operation), "invalid operation")
    await stopped()
    with gate._lock():
        state = gate._read()
        require(
            state.get("operation") == operation
            and state["active"] in strata_fence.PHASES,
            "owner changed",
        )
    if state["active"] == "RUNNING":
        gate.reserve(
            service.node, state["generation"], operation, state["target"], "finish"
        )
    await service.perform(
        {
            "v": 2,
            "role": service.role,
            "node": service.node,
            "operation": operation,
            "target": state["target"],
            "action": "release",
            "ticket": state["generation"],
            "nonce": uuid.uuid4().hex,
        }
    )


async def clear_local(engine, path, operation):
    """Release only the interrupted client after a fresh proof of idle ingress."""
    cfg = engine.cfg.strata
    with (
        engine.lock("orchestrator"),
        engine.lock(strata_lease.LOCK),
        engine.lock("strata-mode"),
    ):
        old = engine.providers.read("strata-operation")
        require(
            cfg.admission_bridge
            and old.get("operation_id") == operation
            and old.get("state") in strata_mode.LIVE | {"UNCERTAIN"},
            "operation mismatch",
        )
        require(
            not strata_lease.held(engine) and not strata_lease.blocked(engine), "busy"
        )
        await stopped()
        await rpc(
            path,
            "coordinator",
            cfg.fence_node_id,
            operation,
            old["mode"],
            "offer",
            None,
        )
        with engine.transaction():
            require(
                not strata_lease.held(engine)
                and not strata_lease.blocked(engine)
                and engine.providers.read("strata-operation") == old,
                "busy",
            )
            updated = old | {
                "state": "REFUSED",
                "reason": "interrupted",
                "updated": time.time(),
            }
            engine.providers.save("strata-operation", **updated)
            require(
                engine.db.execute(
                    "UPDATE strata_operations SET state=?,reason=?,updated=? WHERE id=?",
                    ("REFUSED", "interrupted", updated["updated"], operation),
                ).rowcount
                == 1,
                "missing operation",
            )
            engine.emit(
                "STRATA_MODE",
                source="control",
                payload={
                    "operation_id": operation,
                    "state": "REFUSED",
                    "reason": "interrupted",
                },
            )


def main():
    import argparse

    from .policy import load
    from .store import Store

    parser = argparse.ArgumentParser()
    parser.add_argument("socket", type=Path)
    sub = parser.add_subparsers(dest="role", required=True)
    for role in ROLES:
        sub.add_parser(role)
    coord = sub.add_parser("coordinator")
    for arg in ("directory", "laptop", "node"):
        coord.add_argument(arg, type=Path)
    coord.add_argument("--reconcile")
    sub.add_parser("clear-client").add_argument("operation")
    args = parser.parse_args()
    if args.role == "clear-client" or getattr(args, "reconcile", None):
        require(
            sys.stdin.isatty()
            and input(
                "Only after stopping both schedulers, mode actions, inference, and draining pending deliveries type STOPPED: "
            )
            == "STOPPED",
            "operator required",
        )
    os.umask(0o077)

    async def serve():
        if args.role == "clear-client":
            from .engine import Engine

            await clear_local(Engine(load()), args.socket, args.operation)
            return
        if args.role in ROLES:
            cfg = load()
            path = cfg.state / "state.sqlite"
            before = path.stat()
            service = Participant(Store(cfg), args.role)
            with service.store.lock("strata-bridge"):
                require(os.path.samestat(before, path.stat()), "database replaced")
                async with await listen(args.socket, service) as server:
                    await server.serve_forever()
            return
        else:
            service = Coordinator(
                strata_fence.Fence(args.directory), args.laptop, args.node
            )
            if args.reconcile:
                require(not args.socket.exists(), "coordinator still present")
                await reconcile(service, args.reconcile)
                return
        async with await listen(args.socket, service) as server:
            await server.serve_forever()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
