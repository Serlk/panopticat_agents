"""Persistent ownership for Strata. The question and response never enter this table."""

import asyncio
import json
import sqlite3
import time
import uuid
from contextlib import ExitStack, contextmanager

from . import delivery
from . import strata_fence as fence
from .policy import require
from .runtime import Failure
from .store import WriterBusy, contended, immediate_writer, move, sqlite_full

SCHEMA = """
CREATE TABLE IF NOT EXISTS strata_operations(id TEXT PRIMARY KEY,mode TEXT,state TEXT,reason TEXT,updated REAL);
CREATE TABLE IF NOT EXISTS gpu_barrier(ticket TEXT PRIMARY KEY,operation TEXT,target TEXT,node TEXT,role TEXT,released INTEGER NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS gpu_exclusive ON gpu_barrier(released) WHERE released=0;
CREATE TABLE IF NOT EXISTS remote_inference(
 node TEXT PRIMARY KEY, attempt TEXT UNIQUE NOT NULL, project TEXT, task TEXT,
 phase TEXT NOT NULL, acquired REAL NOT NULL, heartbeat REAL NOT NULL,
 peer TEXT, generation TEXT);
"""
LOCK = "strata-inference"


def current(e):
    return e.db.execute("SELECT * FROM remote_inference WHERE node='strata'").fetchone()


def held(e):
    return (
        e.db.execute("SELECT 1 FROM gpu_barrier WHERE released=0").fetchone()
        is not None
    )


def blocked(e):
    return e is not None and current(e) is not None


def projection(e, pid):
    row = current(e)
    if row is None:
        return []
    state = (
        "VERIFYING"
        if row["phase"] == "VERIFYING"
        else ("ACTIVE" if 0 <= time.time() - row["heartbeat"] < 30 else "STALE")
    )
    return [
        {
            "device": "GPU",
            "kind": "REMOTE_INFERENCE",
            "state": state,
            "since": row["acquired"],
            "heartbeat": row["heartbeat"],
            "task_id": row["task"] if pid and pid == row["project"] else None,
        }
    ]


class Unconfirmed(Failure):
    """The POST may have reached inference even if a peer has since drained it."""


@contextmanager
def defer_write(e):
    """Only for idempotent maintenance. A later tick rereads the durable row."""
    try:
        yield
    except WriterBusy:
        if e.db.in_transaction:
            raise
    except sqlite3.Error as exc:
        if e.db.in_transaction or not (sqlite_full(exc) or contended(exc)):
            raise


@contextmanager
def dispatch_writer(e):
    # A busy writer must veto the request before POST, or retain an
    # uncertain attempt after POST. Do not retry the transport.
    with defer_write(e):
        with immediate_writer(e):
            yield
        return
    raise Failure("lease_storage")


def heartbeat(e):
    if token := getattr(e, "strata_attempt", None):
        with defer_write(e), immediate_writer(e):
            e.db.execute(
                "UPDATE remote_inference SET heartbeat=? WHERE attempt=? AND phase!='VERIFYING'",
                (time.time(), token),
            )


def retire(e, token):
    # A failed cleanup must preserve the transport error or cancellation.
    # Both phases continue blocking dispatch until this transaction commits.
    with defer_write(e), immediate_writer(e):
        if release(e, token, "READY"):
            return
        if e.db.execute(
            "UPDATE remote_inference SET phase='VERIFYING' WHERE attempt=? AND phase='SENDING'",
            (token,),
        ).rowcount:
            e.providers.quarantine_strata()
            e.emit("STRATA_LEASE_UNCERTAIN", source="strata", level="warning")


def release(e, token, phase):
    return (
        e.db.execute(
            "DELETE FROM remote_inference WHERE attempt=? AND phase=?", (token, phase)
        ).rowcount
        == 1
    )


class Attempt:
    def __init__(self, e, project, task):
        self.e = e
        self.project = project
        self.task = task
        self.in_flight = False
        self.sent = False
        self.token = uuid.uuid4().hex
        self.peer = e.cfg.strata.fence_node_id

    @contextmanager
    def own(self):
        e = self.e
        with ExitStack() as stack:
            try:
                stack.enter_context(e.lock(LOCK))
            except ValueError:
                raise Failure("mode_blocked") from None
            now = time.time()
            from .strata_mode import LIVE

            with dispatch_writer(e):
                if (
                    e.providers.read("strata-operation").get("state")
                    in LIVE | {"UNCERTAIN"}
                    or (
                        e.providers.read("strata-controller")
                        and e.providers.adapters["strata"].node is None
                    )
                    or blocked(e)
                    or held(e)
                    or e.providers.read("pool/strata").get("reason") == "uncertain"
                ):
                    raise Failure("mode_blocked")
                e.db.execute(
                    "INSERT INTO remote_inference VALUES('strata',?,?,?,'READY',?,?,?,NULL)",
                    (self.token, self.project, self.task, now, now, self.peer),
                )
            e.strata_attempt = self.token
            try:
                yield self
            except Failure as exc:
                if self.in_flight:
                    raise Unconfirmed(exc.reason, exc.until) from None
                raise
            except (
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
                KeyError,
                OSError,
            ) as exc:
                if self.in_flight:
                    raise Unconfirmed("invalid_reply") from exc
                raise
            finally:
                e.strata_attempt = None
                retire(e, self.token)

    def sending(self, epoch):
        if self.peer and not fence.valid(epoch):
            raise Failure("mode_blocked")
        with dispatch_writer(self.e):
            if not self.e.db.execute(
                "UPDATE remote_inference SET phase='SENDING',generation=?,heartbeat=? WHERE attempt=? AND phase='READY'",
                (epoch, time.time(), self.token),
            ).rowcount:
                raise Failure("mode_blocked")
        self.in_flight = self.sent = True

    def received(self):
        with dispatch_writer(self.e):
            if not self.e.db.execute(
                "UPDATE remote_inference SET phase='READY',generation=NULL WHERE attempt=? AND phase='SENDING'",
                (self.token,),
            ).rowcount:
                raise Failure("uncertain")
        self.in_flight = False


def recover(e):
    """Acquire the kernel lock first. A stale heartbeat never steals ownership."""
    row = current(e)
    if not row or row["phase"] == "VERIFYING":
        return
    with ExitStack() as stack:
        try:
            stack.enter_context(e.lock(LOCK))
        except ValueError:
            return
        retire(e, row["attempt"])


def prepared(e, t):
    """Prove that the current assignment never reached model admission."""
    attempts = t.get("attempts")
    if not attempts or not isinstance(attempts[-1], dict):
        return False
    last = attempts[-1]
    event_id = last.get("assignment_event")
    if not (
        t["status"] == "RUNNING"
        and t.get("provider") == t.get("owner") == last.get("provider") == "strata"
        and last.get("delivery") == "PREPARED"
        and not last.get("end")
        and last.get("at")
        and type(event_id) is int
        and 0 < event_id < 2**63
        and e.providers.stopped(t)
    ):
        return False
    key = t["task_id"]
    row = e.db.execute(
        """SELECT sanitized_payload FROM events WHERE event_id=?
        AND event_type='PROVIDER_ASSIGNED' AND source='worker' AND schema_version=1
        AND project_id=? AND task_id=? AND correlation_id=?""",
        (event_id, t["project"], key, key),
    ).fetchone()
    if not row:
        return False
    try:
        record = json.loads(row[0])
    except (ValueError, TypeError, RecursionError):
        return False
    if not isinstance(record, dict) or record.get("replay") != delivery.evidence(
        t, "PREPARED"
    ):
        return False
    # A stale task row must not override a recorded handoff to the adapter.
    prefix = delivery.dispatch_prefix(key, len(attempts))
    return not e.db.execute(
        "SELECT 1 FROM events WHERE dedupe>=? AND dedupe<? LIMIT 1",
        (prefix, prefix + "\uffff"),
    ).fetchone()


def detached(e, t):
    """A retained remote fence is not a running local worker."""
    row = current(e)
    return bool(
        t["owner"] == "strata"
        and row
        and row["task"] == t["task_id"]
        and row["project"] == t["project"]
        and row["phase"] == "VERIFYING"
        and not e.db.execute(
            "SELECT 1 FROM units WHERE task=?", (t["task_id"],)
        ).fetchone()
    )


def recover_jobs(e):
    """Retry only a failed local decision. Do not retry inference here."""
    for key, original in list(e.strata_recovery.items()):
        try:
            with e.lock(key), immediate_writer(e):
                e.assert_current()
                # A deferred pass may outlive the project's grant or root.
                try:
                    t = e.task(key)
                except (ValueError, OSError):
                    del e.strata_recovery[key]
                    continue
                if e._recovery_key(t) == original:
                    ready = prepared(e, t)
                    if not ready:
                        e.providers.quarantine_strata()
                    if e.db.execute(
                        "SELECT 1 FROM signals WHERE id=? AND reason='cancel'", (key,)
                    ).fetchone():
                        if t.get("attempts"):
                            last = t["attempts"][-1]
                            if not ready:
                                last["delivery"] = "UNKNOWN"
                            last.update(end=time.time(), reason="cancel")
                        move(t, "CANCELLED")
                        e.save(t)
                    else:
                        e.providers.waiting(t, "interrupted" if ready else "uncertain")
                    e.providers.release_probe("strata", key)
            del e.strata_recovery[key]
        except ValueError as exc:
            if str(exc) != "busy":
                raise
        except WriterBusy:
            return
        except sqlite3.Error as exc:
            if not sqlite_full(exc) or e.db.in_transaction:
                raise
            return


def resolved(e, token):
    with immediate_writer(e):
        if not release(e, token, "VERIFYING"):
            return False
        # The existing breaker still requires a subsequent health check.
        e.emit("STRATA_LEASE_RESOLVED", source="strata")
    return True


async def verify(e, a):
    """No wake-up, new POST, or release based on a snapshot of utilization."""
    from .strata import Client

    recover(e)
    row = current(e)
    if row is None:
        return True
    if (
        row["phase"] != "VERIFYING"
        or not row["peer"]
        or row["peer"] != e.cfg.strata.fence_node_id
        or not fence.valid(row["generation"])
        or not isinstance(a.client, Client)
        or a.client.peer != row["peer"]
        or a.client.node is not a.node
        or a.lock.locked()
        or (a.node and a.node.admission())
    ):
        return False
    async with a.lock:
        try:
            async with asyncio.timeout(6):
                status = await a.client.request("/v1/status")
        except (Failure, TimeoutError, OSError) as exc:
            a.metrics = {}
            a.checked = time.monotonic()
            if isinstance(exc, Failure) and exc.reason == "auth":
                a.health = "AUTH_REQUIRED"
                a.client = None
            else:
                a.health = "PROVIDER_UNAVAILABLE"
            return False
        if (
            not e.cfg.strata.enabled
            or row["peer"] != e.cfg.strata.fence_node_id
            or (a.node and a.node.admission())
        ):
            return False
        epoch = fence.generation(status.get(fence.KEY), row["peer"])
        return bool(
            epoch and epoch != row["generation"] and resolved(e, row["attempt"])
        )


async def confirm_offline(e, token):
    """Operator has drained delivery and stopped the peer, verify the controller too."""
    from .strata_mode import command

    with e.lock(LOCK):
        row = current(e)
        require(
            row and row["attempt"] == token and row["phase"] == "VERIFYING",
            "owner changed",
        )
        # Legacy HTTP-only installations must also prove the local tunnel
        # listener is gone. Never downgrade a previously bound controller.
        from .strata_mode import Refused

        try:
            s = await command("status")
        except Refused as exc:
            if (
                str(exc) != "not_installed"
                or e.providers.read("strata-controller")
                or e.providers.read("strata-operation")
            ):
                raise
            try:
                async with asyncio.timeout(2):
                    _, writer = await asyncio.open_connection("127.0.0.1", 18080)
            except ConnectionRefusedError:
                require(resolved(e, token), "owner changed")
                return
            writer.close()
            raise ValueError("tunnel still listening")
        require(
            s["mode"] == "gaming"
            and s["manual"]
            and s["service"] == "inactive"
            and not s["loaded"]
            and s["active"] == 0
            and s["queued"] == 0,
            "manual gaming mode with stopped service required",
        )
        require(resolved(e, token), "owner changed")


def main():
    import argparse
    import sys

    from .engine import Engine
    from .policy import load

    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-drained")
    args = parser.parse_args()
    require(sys.stdin.isatty(), "operator terminal required")
    e = Engine(load())
    with e.lock("orchestrator"):
        recover(e)
        row = current(e)
        if args.confirm_drained is not None:
            require(
                row
                and row["phase"] == "VERIFYING"
                and row["attempt"] == args.confirm_drained,
                "owner changed",
            )
            require(
                input(
                    "Only after stopping the remote service and draining the tunnel, type DRAINED to attest: "
                )
                == "DRAINED",
                "cancelled",
            )
            asyncio.run(confirm_offline(e, args.confirm_drained))
            print("confirmed")
        elif row:
            print(row["phase"], row["attempt"])
        else:
            print("free")


if __name__ == "__main__":
    main()
