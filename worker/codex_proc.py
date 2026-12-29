"""Collect local Codex memory metrics from Linux procfs and sysfs."""

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

_METRICS = {
    "pss": "Pss",
    "anon": "Pss_Anon",
    "file": "Pss_File",
    "swap": "SwapPss",
    "dirty": "Private_Dirty",
}
_CODEX_EXE = re.compile(r"codex(?:-(?:x86_64|aarch64)-unknown-linux-(?:gnu|musl))?")
_CODEX_COMM = {"codex"} | {
    f"codex-{arch}-unknown-linux"[:15] for arch in ("x86_64", "aarch64")
}
_CODEX_HELPERS = {
    name[:15]
    for name in (
        "codex app-server",
        "codex mcp-server",
        "codex-app-server",
        "codex-mcp-server",
        "codex-linux-sandbox",
        "codex-apply-patch",
        "codex-exec",
        "codex-helper",
    )
}
_ZRAM = re.compile(r"zram[0-9]+")
_UNIT = re.compile(r"[A-Za-z0-9_.@:\\-]+\.service")
_MAX_ANCESTRY = 128


@dataclass(frozen=True)
class _Process:
    pid: int
    name: str
    state: str
    ppid: int
    tty: int
    start: int

    @property
    def live(self):
        return self.state not in {"Z", "X", "x"}


def _read(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse_stat(pid, value):
    # comm can contain spaces, newlines and parentheses, including a closing ')'.
    head, sep, payload = value.rpartition(")")
    prefix = f"{pid} ("
    if not sep or not head.startswith(prefix):
        return None
    fields = payload.split()
    if len(fields) < 20:
        return None
    try:
        ppid, tty, start = int(fields[1]), int(fields[4]), int(fields[19])
    except ValueError:
        return None
    if ppid < 0 or start < 0:
        return None
    return _Process(pid, head[len(prefix) :], fields[0], ppid, tty, start)


def _kib_fields(value):
    fields = {}
    for line in value.splitlines():
        key, sep, data = line.partition(":")
        parts = data.split()
        if (
            sep
            and len(parts) == 2
            and parts[1] == "kB"
            and parts[0].isascii()
            and parts[0].isdecimal()
        ):
            fields[key] = int(parts[0])
    return fields


def _float(value):
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _unsigned(value):
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number >= 0 else None


def _totals(metrics):
    totals = dict.fromkeys(_METRICS, 0)
    for sample in metrics:
        for field in totals:
            if totals[field] is not None:
                value = sample[field]
                totals[field] = None if value is None else totals[field] + value
    return totals


def _session_id(boot, process):
    return hashlib.sha256(f"{boot}:{process.pid}:{process.start}".encode()).hexdigest()


def _tty(value):
    device = value & 0xFFFFFFFF
    major, minor = os.major(device), os.minor(device)
    if 136 <= major <= 143:
        return f"pts/{256 * (major - 136) + minor}"
    if major == 4:
        return f"tty{minor}" if minor < 64 else f"ttyS{minor - 64}"
    return None


def _unit(cgroup):
    # Only the leaf is useful for managed-project matching. Shared ancestor
    # services must not associate all sessions in a delegated cgroup.
    leaf = cgroup.rsplit("/", 1)[-1]
    return leaf if _UNIT.fullmatch(leaf) else None


def _owners(processes, roots, foreign):
    owners = {pid: pid for pid in roots}
    incomplete = False
    for process in processes.values():
        current = process
        path = set()
        while current.pid not in owners:
            if current.pid in path:
                incomplete = True
                break
            path.add(current.pid)
            parent = processes.get(current.ppid)
            if parent is None:
                incomplete |= current.ppid > 1 and current.ppid not in foreign
                break
            if parent.start > current.start:
                incomplete = True
                break
            current = parent
        owner = None if current.pid in path else owners.get(current.pid)
        owners.update((pid, owner) for pid in path)
    return owners, incomplete


class Collector:
    def __init__(self, proc=Path("/proc"), sys=Path("/sys"), uid=None):
        self.proc = Path(proc)
        self.sys = Path(sys)
        self.uid = os.getuid() if uid is None else uid
        self._clock_ticks = os.sysconf("SC_CLK_TCK")
        self._oom_previous = None

    def _stat(self, pid):
        return _parse_stat(pid, _read(self.proc / str(pid) / "stat"))

    def _same(self, process):
        try:
            if (self.proc / str(process.pid)).stat().st_uid != self.uid:
                return False
        except OSError:
            return False
        current = self._stat(process.pid)
        return (
            current is not None
            and current.live
            and current.start == process.start
            and current.ppid == process.ppid
            and current.name == process.name
        )

    def _is_codex(self, process):
        if process.name[:15] in _CODEX_HELPERS:
            return False
        try:
            target = (self.proc / str(process.pid) / "exe").readlink()
        except OSError:
            return None if process.name in _CODEX_COMM else False
        executable = target.name.removesuffix(" (deleted)")
        return _CODEX_EXE.fullmatch(executable) is not None

    def _boot(self):
        return _read(self.proc / "sys" / "kernel" / "random" / "boot_id").strip()

    def _cgroup(self, pid):
        for line in _read(self.proc / str(pid) / "cgroup").splitlines():
            if line.startswith("0::/") and ".." not in line[3:].split("/"):
                return line[3:]
        return ""

    def ancestor(self, peer_pid):
        """Return the nearest current Codex root for a local peer, if verified."""
        boot = self._boot()
        if not boot or peer_pid <= 0:
            return None
        chain = []
        visited = set()
        for _ in range(_MAX_ANCESTRY):
            if peer_pid in visited:
                return None
            visited.add(peer_pid)
            try:
                if (self.proc / str(peer_pid)).stat().st_uid != self.uid:
                    return None
            except OSError:
                return None
            process = self._stat(peer_pid)
            if (
                process is None
                or not process.live
                or (chain and process.start > chain[-1].start)
            ):
                return None
            chain.append(process)
            is_codex = self._is_codex(process)
            if is_codex is None:
                return None
            if is_codex:
                if all(self._same(member) for member in chain) and boot == self._boot():
                    return _session_id(boot, process)
                return None
            if process.ppid <= 0:
                return None
            peer_pid = process.ppid
        return None

    def _snapshot(self):
        processes, foreign = {}, set()
        partial = False
        try:
            for path in self.proc.iterdir():
                if not path.name.isascii() or not path.name.isdecimal():
                    continue
                pid = int(path.name)
                try:
                    if path.stat().st_uid != self.uid:
                        foreign.add(pid)
                        continue
                except OSError:
                    partial = True
                    continue
                process = self._stat(pid)
                if process is None:
                    partial = True
                elif process.live:
                    processes[pid] = process
        except OSError as exc:
            raise OSError("process snapshot unavailable") from exc
        return processes, foreign, partial

    def _memory(self, process):
        try:
            value = (self.proc / str(process.pid) / "smaps_rollup").read_text(
                encoding="utf-8", errors="replace"
            )
        except PermissionError:
            return dict.fromkeys(_METRICS), "smaps_permission_denied"
        except OSError:
            return dict.fromkeys(_METRICS), "smaps_unavailable"
        fields = _kib_fields(value)
        metrics = {key: fields.get(field) for key, field in _METRICS.items()}
        return metrics, "smaps_incomplete" if None in metrics.values() else None

    def _zram(self):
        capacity, used = 0, 0
        try:
            devices = [
                path
                for path in (self.sys / "block").iterdir()
                if _ZRAM.fullmatch(path.name)
            ]
        except OSError:
            return None, None, False
        if not devices:
            return None, None, False
        for path in devices:
            size = _unsigned(_read(path / "disksize"))
            fields = _read(path / "mm_stat").split()
            physical = _unsigned(fields[2]) if len(fields) >= 3 else None
            capacity = None if capacity is None or size is None else capacity + size
            used = None if used is None or physical is None else used + physical
        return (
            None if capacity is None else capacity // 1024,
            None if used is None else used // 1024,
            capacity is None or used is None,
        )

    def _oom(self, boot):
        cgroup = self._cgroup("self")
        previous, self._oom_previous = self._oom_previous, None
        if not boot or not cgroup:
            return None, None
        path = self.sys / "fs" / "cgroup" / cgroup.lstrip("/")
        try:
            before = path.stat()
            value = _read(path / "memory.events")
            after = path.stat()
        except OSError:
            return None, None
        if (before.st_dev, before.st_ino) != (
            after.st_dev,
            after.st_ino,
        ) or cgroup != self._cgroup("self"):
            return None, None
        for line in value.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0] == "oom_kill":
                count = _unsigned(fields[1])
                break
        else:
            return None, None
        if count is None:
            return None, None
        identity = (boot, cgroup, before.st_dev, before.st_ino)
        self._oom_previous = (identity, count)
        scope = _unit(cgroup) or (
            "cgroup-v2 /" if cgroup == "/" else "cgroup-v2 (Panopticat)"
        )
        if previous is not None and previous[0] == identity and count >= previous[1]:
            return count - previous[1], scope
        return None, scope

    def _system(self, boot):
        info = _kib_fields(_read(self.proc / "meminfo"))
        system = {
            "available": info.get("MemAvailable"),
            "swap_total": info.get("SwapTotal"),
            "swap_free": info.get("SwapFree"),
            "psi_some": None,
            "psi_full": None,
        }
        for line in _read(self.proc / "pressure" / "memory").splitlines():
            level, _, data = line.partition(" ")
            if level in {"some", "full"}:
                for field in data.split():
                    if field.startswith("avg10="):
                        system[f"psi_{level}"] = _float(field[6:])
                        break
        partial = None in system.values()
        capacity, used, zram_partial = self._zram()
        oom_delta, oom_scope = self._oom(boot)
        system.update(
            zram_capacity=capacity,
            zram_used=used,
            oom_delta=oom_delta,
            oom_scope=oom_scope,
        )
        return system, partial or zram_partial

    def sample(self):
        boot = self._boot()
        system, partial = self._system(boot)
        if not boot:
            raise OSError("boot identity unavailable")
        uptime_fields = _read(self.proc / "uptime").split()
        uptime = _float(uptime_fields[0]) if uptime_fields else None
        processes, foreign, snapshot_partial = self._snapshot()
        classification = {
            pid: self._is_codex(process) for pid, process in processes.items()
        }
        roots = {pid for pid, is_codex in classification.items() if is_codex}
        owners, ancestry_partial = _owners(processes, roots, foreign)
        partial |= (
            snapshot_partial
            or ancestry_partial
            or uptime is None
            or None in classification.values()
        )

        metrics, errors, units = {}, {}, {}
        for pid, owner in owners.items():
            if owner is None:
                continue
            process = processes[pid]
            if not self._same(process):
                continue
            metrics[pid], errors[pid] = self._memory(process)
            if pid in roots:
                units[pid] = _unit(self._cgroup(pid))
            if not self._same(process):
                metrics.pop(pid)

        # Recheck the whole selected tree after I/O. If an intermediate PID
        # changed while another rollup was read, its descendants are unowned.
        valid = {pid: processes[pid] for pid in metrics if self._same(processes[pid])}
        current_roots = {
            pid
            for pid in roots
            if pid in valid and self._is_codex(valid[pid]) and self._same(valid[pid])
        }
        for pid in roots - current_roots:
            valid.pop(pid, None)
        current_owners, changed_ancestry = _owners(valid, current_roots, foreign)
        partial |= changed_ancestry or current_roots != roots
        children = {pid: [] for pid in current_roots}
        lost = set()
        working = set()
        for pid, owner in owners.items():
            if owner not in current_roots or pid == owner:
                continue
            working.add(owner)
            if current_owners.get(pid) == owner:
                children[owner].append(pid)
            else:
                lost.add(owner)
        for pid in roots:
            parent = processes[pid].ppid
            outer = owners.get(parent)
            if (
                outer in current_roots
                and outer != pid
                and processes[parent].start <= processes[pid].start
            ):
                working.add(outer)

        rows = []
        for pid in sorted(current_roots):
            process = processes[pid]
            descendants = children[pid]
            children_metrics = (
                dict.fromkeys(_METRICS)
                if pid in lost
                else _totals(metrics[child] for child in descendants)
            )
            issues = {errors[member] for member in (pid, *descendants)} - {None}
            if pid in lost:
                issues.add("ancestry_changed")
            partial |= bool(issues)
            largest = sorted(
                (child for child in descendants if metrics[child]["pss"] is not None),
                key=lambda child: (-metrics[child]["pss"], child),
            )[:10]
            rows.append(
                {
                    "id": _session_id(boot, process),
                    "pid": pid,
                    "tty": _tty(process.tty),
                    "uptime": max(0, uptime - process.start / self._clock_ticks)
                    if uptime is not None
                    else None,
                    "client": metrics[pid],
                    "children": children_metrics,
                    "tree": _totals((metrics[pid], children_metrics)),
                    "top": [
                        {
                            "pid": child,
                            "name": valid[child].name,
                            "pss": metrics[child]["pss"],
                        }
                        for child in largest
                    ],
                    "error": ", ".join(sorted(issues)) if issues else None,
                    "working": pid in working,
                    "unit": units[pid],
                }
            )
        if boot != self._boot():
            self._oom_previous = None
            raise OSError("boot identity unavailable")
        return {
            "system": system,
            "rows": rows,
            "partial": partial,
            "tree_incomplete": snapshot_partial
            or ancestry_partial
            or None in classification.values()
            or current_roots != roots,
        }
