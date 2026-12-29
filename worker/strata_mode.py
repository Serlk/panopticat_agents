"""Private node control. The SSH wrapper never constitutes an admission fence."""

import asyncio
import os
import signal
import stat
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import strata, strata_lease
from .policy import Strict, require
from .runtime import Failure
from .store import immediate_writer
from .strata_profiles import DEPLOYMENTS, FILES

CONTROLLER = Path.home() / ".local/bin/strata-mode"
ACTIONS = ("ai", "gaming", "standby", "auto")
LIVE = {"BARRIER", "DRAIN", "SWITCH", "VERIFY", "RECONCILE"}
SAFE_ERRORS = {
    "busy",
    "low_free_vram",
    "verification_failed",
    "offline",
    "game_active",
    "timeout",
    "invalid_status",
}


class Change(Strict):
    mode: Literal["ai", "gaming", "standby", "auto"]
    operation_id: str = Field(pattern="^[0-9a-f]{32}$")


class StorageUnavailable(Exception):
    """No mode transition was committed. Do not retry the transport."""


class Superseded(Exception):
    """A different operation or an operator already owns this state."""


class Refused(Exception):
    pass


def projected(data):
    if not isinstance(data, dict):
        raise Refused("invalid_status")
    if "error" in data:
        code = data["error"]
        raise Refused(
            code
            if isinstance(code, str) and code in SAFE_ERRORS
            else "controller_error"
        )
    if data.get("mode") not in (
        "ai",
        "gaming",
        "standby",
        "busy",
        "offline",
        "transition",
        "unready",
    ):
        raise Refused("invalid_status")
    result = {"mode": data["mode"]}
    for key in ("manual", "game", "auto", "loaded"):
        if type(data.get(key)) is not bool:
            raise Refused("invalid_status")
        result[key] = data[key]
    for key in ("active", "queued"):
        v = data.get(key)
        if v is not None and (type(v) is not int or not 0 <= v <= 100000):
            raise Refused("invalid_status")
        result[key] = v
    for key, limit in {
        "busy_pct": 100,
        "hotspot_c": 250,
        "watts": 5000,
        "vram_mib": 10**7,
        "ram_available_mib": 10**9,
    }.items():
        v = data.get(key)
        if type(v) in (float, int) and 0 <= v <= limit:
            result[key] = v
    for key, allowed in (
        ("service", ("active", "inactive", "activating", "deactivating", "failed")),
        (
            "profile",
            (*FILES, "compact-64.json", "auto-64.json"),
        ),
        ("model", tuple(DEPLOYMENTS)),
    ):
        result[key] = data.get(key) if data.get(key) in allowed else "UNKNOWN"
    context = data.get("context")
    if type(context) is int and 0 < context <= 10**7:
        result["context"] = context
    return result


async def command(action):
    if action not in (*ACTIONS, "status"):
        raise Refused("invalid_action")
    try:
        info = CONTROLLER.lstat()
        if (
            CONTROLLER.resolve() != CONTROLLER
            or info.st_uid != os.getuid()
            or info.st_mode & 0o022
            or not stat.S_ISREG(info.st_mode)
        ):
            raise Refused("unsafe_controller")
        p = await asyncio.create_subprocess_exec(
            str(CONTROLLER),
            action,
            stdin=-3,
            stdout=-1,
            stderr=-3,
            cwd="/",
            env={"PATH": "/usr/bin", "HOME": str(Path.home()), "LANG": "C.UTF-8"},
            start_new_session=True,
            limit=8192,
        )
    except FileNotFoundError:
        raise Refused("not_installed") from None
    except (OSError, RuntimeError):
        raise Refused("offline") from None
    try:
        async with asyncio.timeout(7 if action == "status" else 150):
            raw = bytearray()
            while chunk := await p.stdout.read(8193 - len(raw)):
                raw.extend(chunk)
                if len(raw) > 8192:
                    raise Refused("output_limit")
            code = await p.wait()
            if not raw:
                raise Refused("offline")
            result = projected(strata.parse(bytes(raw)))
            if code:
                raise Refused("offline")
            return result
    except TimeoutError:
        raise Refused("timeout") from None
    except (Failure, OSError):
        raise Refused("invalid_status") from None
    finally:
        if p.returncode is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await p.wait()


class Admission:
    """Optional operator-installed bridge, separate from the five-verb mode wrapper.

    A grant must stay latched across disconnects until explicit release. Both
    schedulers and the node's inference ingress must acknowledge the same id.
    """

    def __init__(self, enabled, peer=None):
        self.peer = peer
        self.ticket = None
        self.target = None
        self.enabled = enabled
        self.path = Path("/run/user") / str(os.getuid()) / "strata-admission.sock"

    def available(self):
        if not self.enabled:
            return False
        try:
            st = self.path.lstat()
            return (
                self.path.resolve() == self.path
                and stat.S_ISSOCK(st.st_mode)
                and st.st_uid == os.getuid()
                and not st.st_mode & 0o077
            )
        except (OSError, RuntimeError):
            return False

    async def exchange(self, verb, op):
        if not self.available():
            raise Refused("no_shared_barrier" if verb == "hold" else "barrier_unknown")
        from .strata_bridge import rpc
        from .strata_fence import NotAcquired

        if not self.peer:
            raise Refused("barrier_unknown")
        offering = verb == "hold"
        try:
            if offering:
                self.ticket = await rpc(
                    self.path, "coordinator", self.peer, op, self.target, "offer", None
                )
            offering = False
            await rpc(
                self.path, "coordinator", self.peer, op, self.target, verb, self.ticket
            )
        except NotAcquired:
            raise Refused("busy") from None
        except (ValueError, OSError, TimeoutError, Failure, OverflowError):
            raise Refused("busy" if offering else "barrier_unknown") from None


class Node:
    def __init__(self, e, a):
        self.e = e
        self.adapter = a
        self.gate = Admission(e.cfg.strata.admission_bridge, e.cfg.strata.fence_node_id)
        if not e.providers.read("strata-controller"):
            self.e.providers.save("strata-controller", installed=True)
        self._owner = None
        self._receipt = None
        self.status = {}
        self.last = 0
        self.error = ""
        self.guard = asyncio.Lock()
        self.running = None
        self.op = e.providers.read("strata-operation")
        self.blocked = (
            self.op.get("state") in LIVE or self.op.get("state") == "UNCERTAIN"
        )
        self.last_request = -10
        self.checked = -10
        self.delay = 2
        a.node = self

    def reason(self, *, existing=False):
        if not existing and (self.blocked or strata_lease.held(self.e)):
            return "MODE_DRAIN"
        if self.error or not self.last or not 0 <= time.time() - self.last < 36:
            return "MODE_UNKNOWN"
        x = self.status
        if x["game"]:
            return "STEAM"
        if x["manual"] or x["mode"] == "gaming":
            return "GAMING"
        if x["mode"] in ("transition", "busy", "offline", "unready"):
            return x["mode"].upper()
        if not DEPLOYMENTS[self.e.cfg.strata.model].accepts(x):
            return "PROFILE_UNSUPPORTED"
        if x["service"] != "active":
            return "UNREADY"
        if x["mode"] == "standby" and not x["loaded"]:
            return "AUTO_SLEEP" if x["auto"] else "STANDBY"
        return "" if x["mode"] == "ai" and x["loaded"] else "UNREADY"

    def admission(self, *, existing=False):
        """Check ordinary inference eligibility, never authorize a mode change."""
        reason = self.reason(existing=existing)
        if reason in {"STANDBY", "AUTO_SLEEP"}:
            if self.blocked:
                return "MODE_DRAIN"
        elif reason:
            return reason
        if self.status["active"] != 0 or self.status["queued"] != 0:
            return "node_busy"
        return ""

    def projection(self):
        return {
            "host": "Strata GPU",
            "expected_model": self.e.cfg.strata.model,
            "expected_profile": DEPLOYMENTS[self.e.cfg.strata.model].filename(
                self.status.get("auto")
            ),
            "status": self.status,
            "last": self.last,
            "reason": self.error or self.reason(),
            "operation": self.op or None,
            "interlock": self.gate.available(),
            "receipt_pending": self._receipt is not None,
        }

    async def poll(self, force=False):
        self.recover()
        async with self.guard:
            if not force and time.monotonic() - self.checked < 10:
                return
            prior = self.reason(existing=True)
            previous = self.status.get("model"), self.status.get("profile")
            try:
                self.status = await command("status")
                self.last = time.time()
                self.error = ""
            except Refused as exc:
                self.error = str(exc)
            self.checked = time.monotonic()
            if prior != self.reason(existing=True) or previous != (
                self.status.get("model"),
                self.status.get("profile"),
            ):
                self.adapter.checked = 0
                # A controller mode change does not restore API credentials.
                if self.adapter.health != "AUTH_REQUIRED":
                    self.adapter.health = "UNKNOWN"
                self.adapter.metrics = {}

    def _publish(self, snapshot):
        self.op = snapshot
        self.blocked = snapshot.get("state") in LIVE | {"UNCERTAIN"}

    def record(self, state, reason="", *, request=None):
        """Publish only a committed receipt, never an attempted state change."""
        data = request.model_dump() if request else self.op
        candidate = data | {"state": state, "reason": reason, "updated": time.time()}
        with strata_lease.defer_write(self.e):
            with immediate_writer(self.e):
                self.e.assert_current()
                prior = self.e.providers.read("strata-operation")
                if request:
                    require(
                        prior.get("state") not in LIVE | {"UNCERTAIN"}
                        and not strata_lease.blocked(self.e)
                        and not strata_lease.held(self.e)
                        and not self.e.db.execute(
                            "SELECT 1 FROM strata_operations WHERE id=?",
                            (request.operation_id,),
                        ).fetchone(),
                        "busy",
                    )
                elif prior != self.op:
                    raise Superseded()
                self.e.providers.save("strata-operation", **candidate)
                self.e.db.execute(
                    "INSERT OR REPLACE INTO strata_operations VALUES (?,?,?,?,?)",
                    (
                        candidate["operation_id"],
                        candidate["mode"],
                        state,
                        reason,
                        candidate["updated"],
                    ),
                )
                self.e.emit(
                    "STRATA_MODE",
                    source="control",
                    payload={k: v for k, v in candidate.items() if k != "updated"},
                )
            self._publish(candidate)
            return
        raise StorageUnavailable()

    def _disown(self):
        self._receipt = None
        if self._owner is not None:
            self._owner.close()
            self._owner = None

    def recover(self):
        """Retry only local persistence. A lost owner's proof cannot be reconstructed."""
        if self.running or self.op.get("state") not in LIVE:
            return
        if self._owner is None:
            with ExitStack() as stack:
                try:
                    stack.enter_context(self.e.lock("strata-mode"))
                except ValueError:
                    return
                self._owner = stack.pop_all()
            self._receipt = ("UNCERTAIN", "interrupted")
        try:
            self.record(*self._receipt)
        except StorageUnavailable:
            return
        except Superseded:
            self._publish(self.e.providers.read("strata-operation"))
        self._disown()
        self.e.event.set()

    def _finish(self, state, reason):
        self.running = None
        self._receipt = (state, reason)
        self.recover()

    def submit(self, request):
        op = request.operation_id
        prior = self.e.db.execute(
            "SELECT * FROM strata_operations WHERE id=?", (op,)
        ).fetchone()
        if prior:
            require(prior["mode"] == request.mode, "reused id")
            return {
                "operation_id": op,
                "mode": prior["mode"],
                "state": prior["state"],
                "reason": prior["reason"],
                "updated": prior["updated"],
            }
        with self.e.lock(strata_lease.LOCK), ExitStack() as stack:
            require(
                not self.running
                and not self.blocked
                and time.monotonic() - self.last_request >= 5,
                "busy",
            )
            stack.enter_context(self.e.lock("strata-mode"))
            self.record("BARRIER", request=request)
            self._owner = stack.pop_all()
            self.last_request = time.monotonic()
        self.running = asyncio.create_task(self.transition())
        return dict(self.op)

    def has_owner(self):
        return (
            strata_lease.blocked(self.e)
            or self.adapter.lock.locked()
            or any(
                j["owner"] == "strata" and j["status"] == "RUNNING"
                for j in self.e.all()
            )
        )

    async def verify(self, target):
        for _ in range(25):
            await self.poll(True)
            if not self.error:
                x = self.status
                if x["game"]:
                    raise Refused("game_active")
                if (
                    target == "gaming"
                    and x["mode"] == "gaming"
                    and x["manual"]
                    and not x["loaded"]
                ):
                    return
                if (
                    target == "standby"
                    and x["mode"] == "standby"
                    and x["service"] == "active"
                    and not x["manual"]
                    and not x["loaded"]
                    and x["active"] == 0
                    and x["queued"] == 0
                ):
                    return
                if self.reason(existing=True) == "PROFILE_UNSUPPORTED":
                    raise Refused("unsupported_profile")
                if (
                    target == "auto"
                    and x["auto"]
                    and self.reason(existing=True) == "AUTO_SLEEP"
                ):
                    return
                if (
                    target in ("auto", "ai")
                    and not self.reason(existing=True)
                    and x["auto"] == (target == "auto")
                ):
                    if (
                        await self.adapter.inspect(self.e.cfg, verifying=True)
                        == "CONFIGURED"
                    ):
                        return
                    if self.adapter.health == "AUTH_REQUIRED":
                        raise Refused("verification_failed")
            await asyncio.sleep(self.delay)
        raise Refused("verification_failed")

    async def transition(self):
        op = self.op["operation_id"]
        target = self.op["mode"]
        held = uncertain = False
        state = "REFUSED"
        reason = ""
        try:
            if self.error or not self.last or not 0 <= time.time() - self.last < 36:
                raise Refused("offline")
            if self.status.get("game"):
                raise Refused("game_active")
            self.gate.target = target
            await self.gate.exchange("hold", op)
            held = True
            self.record("DRAIN")
            async with asyncio.timeout(60):
                while True:
                    await self.poll(True)
                    if self.error:
                        raise Refused(self.error)
                    if self.status["game"]:
                        raise Refused("game_active")
                    if (
                        not self.has_owner()
                        and self.status["active"] == 0
                        and self.status["queued"] == 0
                    ):
                        break
                    await asyncio.sleep(self.delay)
            await self.gate.exchange("check", op)
            if (
                self.status.get("game")
                or self.has_owner()
                or not self.e.cfg.strata.enabled
                or not self.e.providers.options("strata")["enabled"]
            ):
                raise Refused("busy")
            self.record("SWITCH")
            self.adapter.checked = 0
            self.adapter.health = "UNKNOWN"
            self.adapter.metrics = {}
            uncertain = True
            await self.gate.exchange("switch", op)
            self.record("VERIFY")
            async with asyncio.timeout(100):
                await self.verify(target)
            uncertain = False
            state = "COMPLETED"
        except StorageUnavailable:
            # SWITCH is persisted before its RPC. Once sent, retain the fence.
            reason = "storage_busy"
        except (Refused, TimeoutError) as exc:
            reason = (
                str(exc)
                if isinstance(exc, Refused)
                else "busy"
                if self.op["state"] == "DRAIN"
                else "verification_failed"
            )
            state = "REFUSED"
            if reason == "barrier_unknown" or self.op["state"] in (
                "VERIFY",
                "RECONCILE",
            ):
                uncertain = True
        except asyncio.CancelledError:
            uncertain = True
            reason = "interrupted"
            raise
        except Exception:  # noqa: BLE001 - never disclose controller diagnostics
            uncertain = True
            reason = "verification_failed"
        finally:
            try:
                if held and not uncertain:
                    try:
                        await self.gate.exchange("release", op)
                    except asyncio.CancelledError:
                        uncertain, reason = True, "release_unknown"
                        raise
                    except Exception:  # noqa: BLE001 - ambiguous release
                        uncertain, reason = True, "release_unknown"
            finally:
                self._finish("UNCERTAIN" if uncertain else state, reason)

    async def close(self):
        try:
            if self.running:
                task = self.running
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if self.running is task and self.op.get("state") == "BARRIER":
                    # Cancelled before the coroutine ever entered transition.
                    self._finish("REFUSED", "interrupted")
            else:
                self.recover()
        finally:
            # If storage is still unavailable, LIVE remains latched on disk.
            self._disown()
