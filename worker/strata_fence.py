"""Optional Strata ingress primitive. No HTTP listener, shell or model invocation.

The node operator provisions the state directory once. The trusted runtime must
call begin() after authentication and before enqueue, and complete() only once
the underlying job has actually stopped, even if its HTTP client disconnected.
"""

import fcntl
import json
import os
import re
import stat
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

HEADER = "X-Panopticat-Generation"
CHALLENGE = "X-Panopticat-Challenge"
KEY = "panopticat_fence"
TTL = 45


def valid(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{32}", value))


def generation(data, node):
    """Only a ready generation from the explicitly pinned node is usable."""
    if (
        isinstance(data, dict)
        and type(data.get("version")) is int
        and data["version"] == 1
        and valid(node)
        and data.get("node") == node
        and data.get("idle") is True
        and valid(data.get("generation"))
    ):
        return data["generation"]
    return None


PHASES = ("HELD", "RUNNING", "FINISHED", "RELEASING")
MODES = ("gaming", "standby", "auto", "ai")


def reserved(data, node, operation):
    return (
        isinstance(data, dict)
        and type(data.get("version")) is int
        and data["version"] == 1
        and valid(node)
        and node == data.get("node")
        and valid(operation)
        and operation == data.get("operation")
        and data.get("idle") is False
        and data.get("phase") == "FINISHED"
        and data.get("generation") is None
    )


class NotAcquired(ValueError):
    """This generation definitely cannot accept this reservation."""


class Fence:
    """One local filesystem and one directory for all ingress processes on a GPU."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.path = self.root / "state.json"
        s = self.root.lstat()
        if (
            self.root.resolve() != self.root
            or not stat.S_ISDIR(s.st_mode)
            or s.st_uid != os.getuid()
            or s.st_mode & 0o077
        ):
            raise ValueError("private node directory required")

    @classmethod
    def provision(cls, directory):
        Path(directory).mkdir(mode=0o700)
        gate = cls(directory)
        with gate._lock():
            gate._save(uuid.uuid4().hex, uuid.uuid4().hex, False)
        return gate

    @contextmanager
    def _lock(self):
        fd = os.open(self.root / "guard", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _read(self):
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            s = os.fstat(fd)
            if (
                not stat.S_ISREG(s.st_mode)
                or s.st_nlink != 1
                or s.st_uid != os.getuid()
                or s.st_mode & 0o077
                or s.st_size > 1024
            ):
                raise ValueError("unsafe fence state")
            a = json.load(f)
        if (
            not isinstance(a, dict)
            or not valid(a.get("node"))
            or not valid(a.get("generation"))
            or (
                type(a.get("active")) is not bool
                and not (
                    a.get("active") in PHASES
                    and valid(a.get("operation"))
                    and a.get("target") in MODES
                )
            )
            or type(a.get("created")) is not int
        ):
            raise ValueError("invalid fence state")
        return a

    def _save(self, node, epoch, active, **fields):
        a = {
            "node": node,
            "generation": epoch,
            "active": active,
            "created": time.time_ns(),
            **fields,
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=self.root, delete=False) as f:
            json.dump(a, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.path)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return a

    def _current(self):
        a = self._read()
        if not a["active"] and not 0 <= time.time_ns() - a["created"] < TTL * 10**9:
            a = self._save(a["node"], uuid.uuid4().hex, False)
        return a

    def status(self, challenge):
        if not valid(challenge):
            raise ValueError("invalid challenge")
        with self._lock():
            a = self._current()
            return {
                "version": 1,
                "challenge": challenge,
                "node": a["node"],
                "idle": not a["active"],
                **(
                    {"operation": a["operation"], "phase": a["active"]}
                    if a["active"] in PHASES
                    else {}
                ),
                "generation": None if a["active"] else a["generation"],
            }

    def begin(self, expected):
        with self._lock():
            a = self._current()
            if a["active"] or not valid(expected) or a["generation"] != expected:
                raise ValueError("generation refused")
            self._save(a["node"], expected, True)

    def complete(self, expected):
        with self._lock():
            a = self._read()
            if a["active"] is not True or a["generation"] != expected:
                raise ValueError("wrong owner")
            self._save(a["node"], uuid.uuid4().hex, False)

    def reserve(self, node, ticket, op, target, action):
        """Consume an idle generation. Old ingress versions reject non-boolean active."""
        if not all(valid(i) for i in (node, ticket, op)) or target not in MODES:
            raise ValueError("invalid reservation")
        with self._lock():
            a = self._current()
            if a["node"] != node or a["generation"] != ticket:
                raise NotAcquired("stale reservation")
            phase = a["active"]
            if phase is False and action == "hold":
                new = "HELD"
            elif action == "hold" and a.get("operation") != op:
                raise NotAcquired("busy")
            elif a.get("operation") != op or a.get("target") != target:
                raise ValueError("wrong owner")
            elif action == "check" and phase == "HELD":
                return
            elif action == "abort" and phase == "HELD":
                new = "RELEASING"
            elif action == "start" and phase == "HELD":
                new = "RUNNING"
            elif action == "finish" and phase == "RUNNING":
                new = "FINISHED"
            elif action == "releasing" and phase in ("HELD", "FINISHED", "RELEASING"):
                new = "RELEASING"
            elif action == "release" and phase == "RELEASING":
                self._save(node, uuid.uuid4().hex, False)
                return
            else:
                raise ValueError("invalid transition")
            self._save(node, ticket, new, operation=op, target=target)


def operator_status(gate):
    """For the private node terminal only. Do not expose through the status API."""
    with gate._lock():
        state = gate._read()
        return {
            "node": state["node"],
            "interrupted_generation": state["generation"]
            if state["active"] is True
            else None,
        }


def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Provision or reconcile one offline Strata gate"
    )
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--provision", action="store_true")
    group.add_argument("--attest-stopped")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("node operator terminal required")
    gate = Fence.provision(args.directory) if args.provision else Fence(args.directory)
    if args.attest_stopped is not None:
        epoch = args.attest_stopped
        if not valid(epoch) or operator_status(gate)["interrupted_generation"] != epoch:
            parser.error("owner changed")
        if (
            input(
                "Only after stopping ingress, all inference and pending deliveries, type STOPPED to attest: "
            )
            != "STOPPED"
        ):
            parser.error("cancelled")
        gate.complete(epoch)
    print(json.dumps(operator_status(gate)))


if __name__ == "__main__":
    main()
