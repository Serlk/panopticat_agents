"""Network loss vs task delivery. Disposable SQLite and loopback peers only."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import patch

import httpx
import pytest

from worker import center, delivery, provider_api, strata
from worker import strata_fence as fence
from worker import strata_lease as lease
from worker import strata_mode as sm
from worker.engine import Engine
from worker.runtime import Failure

from .test_sqlite_full import full
from .test_strata import DUMMY
from .test_strata_lease import Peer
from .test_strata_mode import make
from .test_system import e as e  # noqa: PLC0414
from .test_system import job, run


def count(e, kind):
    return e.db.execute(
        "SELECT COUNT(*) FROM events WHERE event_type=? AND source='strata'", (kind,)
    ).fetchone()[0]


@contextmanager
def exhaust(e, kind):
    with full(e, "0") as pressure:
        e.db.execute(f"""CREATE TEMP TRIGGER fail_strata BEFORE INSERT ON events
            WHEN NEW.event_type='{kind}'
            BEGIN INSERT INTO pressure VALUES(zeroblob({pressure})); END""")
        try:
            yield
        finally:
            e.db.execute("DROP TRIGGER fail_strata")


def setup_node(e):
    e.register(e.cwd, "demo")
    a = make(e).adapter
    peer = Peer(a.node, fence.Fence.provision(e.root / "remote"))
    return a, peer


@asynccontextmanager
async def lost_socket(a, peer, drop):
    """Abort the actual TCP stream after a GET or after durable POST admission."""
    seen = []
    errors = []

    async def accept(r, w):
        try:
            head = (await r.readuntil(b"\r\n\r\n")).decode("ascii").split("\r\n")
            method, path, _ = head[0].split()
            headers = httpx.Headers([line.split(": ", 1) for line in head[1:] if line])
            body = await r.readexactly(int(headers.get("content-length", 0)))
            seen.append((method, path))
            if path == drop:
                if method == "POST":
                    token = headers[fence.HEADER]
                    peer.gate.begin(token)
                    peer.generations.append(token)
                    peer.posts += 1
                w.transport.abort()
                return
            req = httpx.Request(
                method, "http://localhost" + path, headers=headers, content=body
            )
            response = peer.http(req)
            payload = response.content
            w.write(
                f"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
                + payload
            )
            await w.drain()
        except (
            AssertionError,
            KeyError,
            ValueError,
            OSError,
            asyncio.IncompleteReadError,
        ) as exc:
            errors.append(type(exc).__name__)
        finally:
            w.close()

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        a.client = strata.Client(DUMMY, timeout=2)
        with (
            patch.object(strata, "ORIGIN", f"http://127.0.0.1:{port}"),
            patch.object(sm, "command", side_effect=peer.command),
        ):
            yield seen
        assert not errors


async def submit_read(e):
    i = e.submit(
        job(kind="analyze", provider="strata", role="researcher", paths=["app.py"])
    )["task_id"]
    await e.live[i]
    return e.get(i)


@run
async def test_real_disconnect_before_send_does_not_quarantine(e):
    a, peer = setup_node(e)
    async with lost_socket(a, peer, "/health") as seen:
        t = await submit_read(e)
    assert seen == [("GET", "/health")] and not peer.posts and not lease.current(e)
    assert t["reason"] == "network" and not delivery.ambiguous(t)
    assert e.providers.pool(a)["reason"] == "network"
    assert not count(e, "STRATA_LEASE_UNCERTAIN")


@run
async def test_real_disconnect_after_post_restart_and_fenced_recovery(e):
    a, peer = setup_node(e)
    async with lost_socket(a, peer, strata.CHAT) as seen:
        t = await submit_read(e)
        assert sum(method == "POST" for method, _ in seen) == peer.posts == 1
    assert t["reason"] == "uncertain" and delivery.ambiguous(t)
    assert lease.current(e)["phase"] == "VERIFYING"
    other = Engine(e.cfg, e.cwd, existing=True)
    try:
        await other.recover()
        fresh = make(other).adapter
        again = Peer(fresh.node, fence.Fence(peer.gate.root))
        with patch.object(sm, "command", side_effect=again.command):
            await strata.reconcile(other, fresh)
            assert lease.current(other) and not again.posts
            again.gate.complete(peer.generations[0])
            await strata.reconcile(other, fresh)
            await strata.reconcile(other, fresh)
            assert (
                not lease.current(other) and count(other, "STRATA_LEASE_RESOLVED") == 1
            )
            assert count(e, "FALLBACK_RECOVERED") == 1
            assert (
                not again.posts
                and not other.providers.choose(other.get(t["task_id"]))[0]
            )
            assert (await submit_read(other))[
                "status"
            ] == "COMPLETED" and again.posts == 1
            assert not other.get(t["task_id"]).get("approval")
    finally:
        other.db.close()


@pytest.mark.parametrize("code", [401, 429, 503, 502, 200])
def test_resolving_gpu_before_publication_never_licenses_replay(e, code):
    async def scenario():
        a, peer = setup_node(e)
        other = Engine(e.cfg, e.cwd, existing=True)
        other_node = make(other)
        verifier = Peer(other_node, fence.Fence(peer.gate.root))

        def dispatch(req):
            if req.url.path != strata.CHAT:
                return peer.http(req)
            token = req.headers[fence.HEADER]
            peer.gate.begin(token)
            peer.posts += 1
            peer.gate.complete(token)
            return httpx.Response(code, json={"choices": []})

        a.client.transport = httpx.MockTransport(dispatch)
        invoke = a.invoke
        drained = []

        async def race(*args, **kwargs):
            try:
                return await invoke(*args, **kwargs)
            finally:
                await strata.reconcile(other, other_node.adapter)
                drained.append(not lease.current(other) and not verifier.posts)
                if code == 503:
                    other.providers.record_failure(other_node.adapter, Failure("auth"))

        try:
            with (
                patch.object(sm, "command", side_effect=peer.command),
                patch.object(a, "invoke", race),
            ):
                t = await submit_read(e)
                assert drained == [True] and peer.posts == 1
                assert delivery.ambiguous(t) and t["reason"] == "uncertain"
                assert e.providers.pool(a)["reason"] == ("auth" if code == 503 else "")
                assert (
                    t["attempts"][-1]["transport_error"]
                    == {
                        401: "AUTH_REQUIRED",
                        429: "RATE_LIMITED",
                        503: "NETWORK_ERROR",
                        502: "PROVIDER_UNAVAILABLE",
                        200: "RESULT_UNKNOWN",
                    }[code]
                )
                await strata.reconcile(e, a)
                assert not e.providers.choose(t)[0]
                e.providers.tick()
                assert not e.live and peer.posts == 1
        finally:
            other.db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("new_failure", ["none", "auth", "uncertain", "paused"])
def test_stale_health_response_cannot_clear_a_new_breaker(e, new_failure):
    async def scenario():
        a, peer = setup_node(e)
        other = Engine(e.cfg, e.cwd, existing=True)
        b = make(other).adapter
        Peer(b.node, fence.Fence(peer.gate.root))
        e.providers.quarantine_strata()
        inspect = a.inspect

        async def late(*args):
            health = await inspect(*args)
            if new_failure == "paused":
                other.providers.save("provider/strata", paused=True)
            else:
                await strata.reconcile(other, b)
                assert e.providers.pool(a)["state"] == "CLOSED"
                if new_failure != "none":
                    other.providers.record_failure(b, Failure(new_failure))
            return health

        try:
            with (
                patch.object(a, "inspect", late),
                patch.object(sm, "command", side_effect=peer.command),
            ):
                await strata.reconcile(e, a)
            assert count(e, "FALLBACK_RECOVERED") == int(new_failure != "paused")
            assert e.providers.pool(a)["reason"] == {
                "none": "",
                "paused": "uncertain",
            }.get(new_failure, new_failure)
            assert not peer.posts
        finally:
            other.db.close()

    asyncio.run(scenario())


@run
async def test_stale_idle_metrics_cleared_on_transport_failure(e):
    a, peer = setup_node(e)
    assert await a.inspect(e.cfg) == "CONFIGURED"
    assert a.metrics["state"] == "idle"
    async with lost_socket(a, peer, "/metrics"):
        assert await a.inspect(e.cfg) == "PROVIDER_UNAVAILABLE"
        assert not center.strata_status(e)["metrics"]


@pytest.mark.parametrize(
    "point", ["STRATA_LEASE_UNCERTAIN", "STRATA_LEASE_RESOLVED", "FALLBACK_RECOVERED"]
)
def test_full_disk_at_each_receipt(e, point):
    async def scenario():
        a, peer = setup_node(e)
        epoch = peer.gate.status("b" * 32)["generation"]
        with exhaust(e, point):
            with (
                pytest.raises(Failure, match="network"),
                lease.Attempt(e, "demo", None).own() as owner,
            ):
                owner.sending(epoch)
                peer.gate.begin(epoch)
                peer.gate.complete(epoch)
                raise Failure("network")
            if point == "STRATA_LEASE_UNCERTAIN":
                assert lease.current(e)["phase"] == "SENDING"
                await e.recover()
                assert lease.current(e)["phase"] == "SENDING"
            else:
                await strata.reconcile(e, a)
                assert bool(lease.current(e)) == (point == "STRATA_LEASE_RESOLVED")
                assert e.providers.pool(a)["state"] == "OPEN"
            assert count(e, point) == 0 and not e.db.in_transaction
        await strata.reconcile(e, a)
        await strata.reconcile(e, a)
        assert not lease.current(e) and e.providers.pool(a)["state"] == "CLOSED"
        assert not peer.posts
        for kind in (
            "STRATA_LEASE_UNCERTAIN",
            "STRATA_LEASE_RESOLVED",
            "FALLBACK_RECOVERED",
        ):
            assert count(e, kind) == 1

    asyncio.run(scenario())


@run
async def test_live_monitor_waits_for_sqlite_and_reprobes_without_resend(e):
    a, peer = setup_node(e)
    epoch = peer.gate.status("b" * 32)["generation"]
    with lease.Attempt(e, "demo", None).own() as owner:
        owner.sending(epoch)
        peer.gate.begin(epoch)
        peer.gate.complete(epoch)
    a.checked = 0
    other = Engine(e.cfg, e.cwd, existing=True)
    attempted = asyncio.Event()
    real = lease.resolved

    def observe(*args):
        attempted.set()
        return real(*args)

    try:
        with (
            patch.object(sm, "command", side_effect=peer.command),
            patch.object(lease, "resolved", observe),
            patch.object(strata, "MONITOR_INTERVAL", 0.02),
        ):
            with other.transaction():
                monitor = asyncio.create_task(strata.monitor(e))
                await asyncio.wait_for(attempted.wait(), 2)
                assert not monitor.done()
                assert lease.current(e)["phase"] == "VERIFYING"
                assert (
                    not e.db.in_transaction and count(e, "STRATA_LEASE_RESOLVED") == 0
                )
                a.checked = 0
            try:
                async with asyncio.timeout(3):
                    while e.providers.pool(a)["state"] != "CLOSED":
                        await asyncio.sleep(0.01)
                assert not monitor.done() and not lease.current(e)
                assert (
                    count(e, "STRATA_LEASE_RESOLVED")
                    == count(e, "FALLBACK_RECOVERED")
                    == 1
                )
                assert not peer.posts
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
    finally:
        other.db.close()


@pytest.mark.parametrize("point", ["register", "send", "receive", "cancel"])
def test_locked_writer_during_transport(e, point):
    import time

    other = Engine(e.cfg, e.cwd, existing=True)
    try:
        start = time.monotonic()
        if point == "register":
            with (
                other.transaction(),
                pytest.raises(Failure, match="lease_storage"),
                lease.Attempt(e, "demo", None).own(),
            ):
                pytest.fail("uncommitted admission")
            assert not lease.current(e)
        elif point == "send":
            with (
                lease.Attempt(e, "demo", None).own() as owner,
                other.transaction(),
                pytest.raises(Failure, match="lease_storage"),
            ):
                owner.sending(None)
        else:
            with (
                pytest.raises(
                    lease.Unconfirmed if point == "receive" else asyncio.CancelledError
                ),
                lease.Attempt(e, "demo", None).own() as owner,
            ):
                owner.sending(None)
                other.db.execute("BEGIN IMMEDIATE")
                if point == "receive":
                    owner.received()
                else:
                    raise asyncio.CancelledError()
            other.db.rollback()
            assert lease.current(e)["phase"] == "SENDING"
            lease.recover(e)
            assert lease.current(e)["phase"] == "VERIFYING"
        assert time.monotonic() - start < 1.5
        assert not e.db.in_transaction
        assert e.db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
    finally:
        other.db.close()


@pytest.mark.parametrize("sent", [True, False])
def test_local_owner_repair_needs_no_remote_service(e, sent):
    async def scenario():
        a, peer = setup_node(e)
        e.providers.save("provider/strata", paused=True)
        other = Engine(e.cfg, e.cwd, existing=True)
        try:
            with (
                pytest.raises(asyncio.CancelledError),
                lease.Attempt(e, "demo", None).own() as owner,
            ):
                if sent:
                    owner.sending(peer.gate.status("f" * 32)["generation"])
                other.db.execute("BEGIN IMMEDIATE")
                raise asyncio.CancelledError()
            assert lease.current(e)["phase"] == ("SENDING" if sent else "READY")
            other.db.rollback()
            e.cfg.strata.enabled = False
            with (
                patch.object(sm, "command", side_effect=AssertionError),
                patch.object(a, "inspect", side_effect=AssertionError),
            ):
                monitor = asyncio.create_task(strata.monitor(e))
                try:
                    await asyncio.sleep(0)
                    assert not monitor.done() and not peer.posts
                    if sent:
                        assert lease.current(e)["phase"] == "VERIFYING"
                    else:
                        assert not lease.current(e)
                finally:
                    monitor.cancel()
                    await asyncio.gather(monitor, return_exceptions=True)
        finally:
            other.db.close()

    asyncio.run(scenario())


@run
async def test_auth_failure_during_verification_requires_explicit_probe(e):
    a, peer = setup_node(e)
    assert await a.inspect(e.cfg) == "CONFIGURED"
    epoch = peer.gate.status("c" * 32)["generation"]
    with lease.Attempt(e, "demo", None).own() as owner:
        owner.sending(epoch)
        peer.gate.begin(epoch)
        peer.gate.complete(epoch)
    status_requests = []

    def deny(req):
        status_requests.append(req.url.path)
        return httpx.Response(401)

    a.client.transport = httpx.MockTransport(deny)
    with patch.object(strata, "credential", side_effect=AssertionError):
        await strata.reconcile(e, a)
        assert a.health == "AUTH_REQUIRED" and a.client is None and not a.metrics
        e.providers.save("provider/strata", last_success=1)
        assert center.strata_status(e)["health"] == "AUTH_REQUIRED"
        view = next(
            x for x in provider_api.snapshot(e)["providers"] if x["id"] == "strata"
        )
        assert view["auth"] == "AUTH_REQUIRED" and view["breaker"] == "OPEN"
        await strata.reconcile(e, a)
        assert status_requests == ["/v1/status"] and lease.current(e)
    a.client = strata.Client(DUMMY, transport=httpx.MockTransport(peer.http))
    with patch.object(sm, "command", side_effect=peer.command):
        await strata.refresh(e, force=True)
        await strata.reconcile(e, a)
    assert (
        not lease.current(e)
        and not peer.posts
        and e.providers.pool(a)["state"] == "CLOSED"
    )


@pytest.mark.parametrize("stalled", ["/health", strata.CHAT])
def test_invocation_timeout_distinguishes_preflight_from_inference(e, stalled):
    async def scenario():
        a, peer = setup_node(e)
        # Drive the existing asyncio deadline quickly, even if the HTTP
        # transport itself never raises an HTTP-specific timeout.
        cfg = e.cfg.model_copy(
            update={
                "strata": e.cfg.strata.model_copy(
                    update={"request_timeout_seconds": 0.1}
                )
            }
        )
        seen = []

        async def route(req):
            seen.append(req.url.path)
            if req.url.path == stalled:
                await asyncio.Event().wait()
            return peer.http(req)

        a.client.transport = httpx.MockTransport(route)
        reason = "network" if stalled == "/health" else "uncertain"
        with (
            patch.object(sm, "command", side_effect=peer.command),
            pytest.raises(Failure, match=reason),
        ):
            await a.invoke(cfg, None, "test", None, None, guard=lambda: None)
        assert seen.count(stalled) == 1
        assert bool(lease.current(e)) == (stalled == strata.CHAT)

    asyncio.run(scenario())


@pytest.mark.parametrize("op", ["INSERT", "UPDATE", "BOTH"])
def test_failed_before_post_retries_after_local_storage_recovers(e, op):
    async def scenario():
        import time

        a, peer = setup_node(e)
        with patch.object(sm, "command", side_effect=peer.command):
            with full(e, "0") as pressure:
                ops = ["UPDATE", "DELETE"] if op == "BOTH" else [op]
                for statement in ops:
                    e.db.execute(f"""CREATE TEMP TRIGGER fail_{statement} BEFORE {statement} ON remote_inference
                         BEGIN INSERT INTO pressure VALUES(zeroblob({pressure})); END""")
                try:
                    task = await submit_read(e)
                    assert task["status"] == "WAITING_FOR_PROVIDER" and not peer.posts
                    assert (
                        not delivery.ambiguous(task)
                        and task["reason"] == "lease_storage"
                    )
                    assert len(task["attempts"]) == 1
                    assert e.providers.pool(a)["state"] == "OPEN"
                finally:
                    for statement in ops:
                        e.db.execute(f"DROP TRIGGER fail_{statement}")
            lease.recover(e)
            assert not lease.current(e)
            e.providers.save("pool/strata", next=time.time() - 1)
            e.providers.tick()
            i = task["task_id"]
            await e.live[i]
            assert e.get(i)["status"] == "COMPLETED" and peer.posts == 1
            assert e.providers.pool(a)["state"] == "CLOSED"

    asyncio.run(scenario())


@pytest.mark.parametrize("later", [False, True])
def test_failure_at_generation_get(e, later):
    from .test_strata import answer, tool

    async def scenario():
        a, peer = setup_node(e)

        def handle(req):
            if (
                req.url.path == "/v1/status"
                and a.client.attempt
                and peer.posts == int(later)
            ):
                raise httpx.ReadError("test")
            response = peer.http(req)
            if req.url.path == strata.CHAT:
                return httpx.Response(200, json=answer(tool()))
            return response

        a.client.transport = httpx.MockTransport(handle)
        with patch.object(sm, "command", side_effect=peer.command):
            t = await submit_read(e)
            assert delivery.ambiguous(t) == later and peer.posts == int(later)
            assert t["reason"] == ("uncertain" if later else "network")
            assert not lease.current(e)

    asyncio.run(scenario())


@run
async def test_auth_probe_with_idle_node_rearms_only_an_auth_breaker(e):
    a, peer = setup_node(e)
    e.providers.record_failure(a, Failure("auth"))
    a.health = "AUTH_REQUIRED"
    with patch.object(sm, "command", side_effect=peer.command):
        await strata.refresh(e)
        assert not peer.endpoints
        await strata.refresh(e, force=True)
        assert e.providers.pool(a)["state"] == "HALF_OPEN"
        assert not peer.posts
        assert (await submit_read(e))["status"] == "COMPLETED"
        assert e.providers.pool(a)["state"] == "CLOSED" and peer.posts == 1
