import asyncio
import json
import os
import re
import signal
import tempfile
import time
import uuid
from contextvars import ContextVar
from pathlib import Path

from . import inspection
from .policy import KHOME, KIMI, ROOT, clean, managed, require
from .toolset import BASELINE, command
from .trees import pack, validate

job_context = ContextVar("job_context", default=None)


class Failure(Exception):
    def __init__(self, reason, until=None):
        self.reason = reason
        self.until = until
        super().__init__(reason)


def classify(error):
    # CLI progress may include untrusted source text. Only inspect the terminal
    # diagnostic, plus a trailing numeric Retry-After if the CLI supplied one.
    parts = error.strip().splitlines()
    error = (
        "\n".join(parts[-2:])
        if parts and parts[-1].lower().startswith("retry-after:")
        else (parts[-1] if parts else "")
    )
    if error.lstrip().startswith(("{", "[tool", "$")):
        return Failure("cli")
    for reason, rx in [
        (
            "auth",
            r"\b401\b|unauthenticated|unauthori[sz]ed|login required|not logged in|please (?:run .*login|log in)|invalid_grant|expired token",
        ),
        ("quota", r"quota|usage limit|insufficient.balance|exceeded.*(?:weekly|daily)"),
        ("rate_limit", r"\b429\b|rate.limit|too many requests"),
        (
            "network",
            r"ECONN|ENOTFOUND|EAI_AGAIN|fetch failed|network|timed? ?out|\b50[0234]\b",
        ),
    ]:
        if re.search(rx, error, re.IGNORECASE):
            retry = re.search(r"(?im)^retry-after:\s*(\d{1,7})\s*$", error)
            return Failure(reason, time.time() + int(retry[1]) if retry else None)
    return Failure("cli")


def base(cfg, carrier=False):
    r = cfg.resource_limits
    args = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        str(32 * 1024**2),
        "--tmpfs",
        "/tmp",
        "--size",
        str(r.disk_mb * 1024**2),
        "--tmpfs",
        "/work",
        "--chdir",
        "/work",
    ]
    env = {
        "PATH": "/usr/bin",
        "HOME": "/tmp",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_NO_INDEX": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Worker",
        "GIT_AUTHOR_EMAIL": "worker@localhost",
        "GIT_COMMITTER_NAME": "Worker",
        "GIT_COMMITTER_EMAIL": "worker@localhost",
    }
    if not carrier and cfg._tools is not None:
        # Expose an explicit /usr/bin surface, including the offline shell baseline.
        # No local host installations. Keep distribution runtime libraries read-only.
        if Path("/usr/local").is_dir():
            args += ["--tmpfs", "/usr/local", "--remount-ro", "/usr/local"]
        args += ["--tmpfs", "/usr/bin"]
        for name in sorted(set(BASELINE + cfg._tools)):
            source = command(name)
            if source:
                args += ["--ro-bind", str(source), "/usr/bin/" + name]
        args += ["--remount-ro", "/usr/bin"]
    if carrier:
        env.update(
            KIMI_CODE_HOME="/profile",
            KIMI_CODE_NO_AUTO_UPDATE="1",
            KIMI_DISABLE_TELEMETRY="1",
            KIMI_DISABLE_CRON="1",
            KIMI_LOOP_MAX_ATTEMPTS_PER_STEP="1",
            KIMI_LOOP_MAX_STEPS_PER_TURN="48",
        )
    for k, v in env.items():
        args += ["--setenv", k, v]
    return args


def progress(line):
    # Only public lifecycle types. Never forward provider messages or reasoning.
    if len(line) > 65536:
        return
    try:
        row = json.loads(line)
    except (ValueError, RecursionError):
        return
    if not isinstance(row, dict):
        return
    kind = row.get("type")
    message = row.get("message")
    if (
        kind == "error"
        and isinstance(message, str)
        and message.lower().startswith("reconnecting")
        and "timed out" in message.lower()
    ):
        return "connection.timeout"
    if kind in (
        "thread.started",
        "turn.started",
        "turn.failed",
        "turn.completed",
        "error",
    ):
        return kind
    item = row.get("item")
    if (
        kind == "item.completed"
        and isinstance(item, dict)
        and item.get("type") == "error"
        and isinstance(item.get("message"), str)
        and item["message"].startswith(
            "Falling back from WebSockets to HTTPS transport."
        )
    ):
        return "connection.https"
    if (
        kind in ("item.started", "item.completed")
        and isinstance(item, dict)
        and item.get("type") == "mcp_tool_call"
    ):
        return "mcp." + kind.split(".")[1]


async def run(cfg, argv, data, bound, timeout, *, codex_events=False):
    r = cfg.resource_limits
    unit = "kimi-worker-" + uuid.uuid4().hex + ".service"
    args = [
        "/usr/bin/systemd-run",
        "--user",
        "--pipe",
        "--wait",
        "--quiet",
        "--collect",
        "--expand-environment=no",
        "--unit",
        unit,
    ]
    job = job_context.get()
    if job and job[0].daemon:
        job[0].db.execute(
            "INSERT INTO units VALUES(?,?,?)", (unit, job[1], time.time())
        )
        if os.environ.get("PANOPTICAT_UNIT") == "1":
            args += [
                "-p",
                "BindsTo=panopticat.service",
                "-p",
                "After=panopticat.service",
            ]
    for prop in (
        "MemoryMax=" + str(r.memory_mb) + "M",
        f"TasksMax={r.processes}",
        f"CPUQuota={r.cpu_percent}%",
        f"RuntimeMaxSec={timeout + 3}",
        "KillMode=control-group",
        "TimeoutStopSec=2",
        "NoNewPrivileges=yes",
        "LimitCORE=0",
        f"LimitFSIZE={r.disk_mb}M",
    ):
        args += ["-p", prop]
    env = {"PATH": "/usr/bin", "XDG_RUNTIME_DIR": "/run/user/" + str(os.getuid())}
    p = await asyncio.create_subprocess_exec(
        *args, *argv, env=env, stdin=-1, stdout=-1, stderr=-1, start_new_session=True
    )

    async def read(stream, n):
        buf = bytearray()
        # Do not stop on reconnect notices. CLI transport fallback shares our deadline.
        watch = job and job[0].daemon and stream is p.stdout and codex_events
        cursor = count = 0
        while chunk := await stream.read(65536):
            if len(buf) + len(chunk) > n:
                raise Failure("output_limit")
            buf.extend(chunk)
            if watch and count < 80:
                while count < 80 and (end := buf.find(b"\n", cursor)) >= 0:
                    action = progress(buf[cursor:end])
                    cursor = end + 1
                    if action:
                        e, i = job
                        t = e.get(i)
                        if t.get("owner") == "codex" and t["status"] == "RUNNING":
                            e.emit(
                                "TASK_PROGRESS",
                                t,
                                source="codex",
                                payload={"action": action},
                            )
                        count += 1
        return bytes(buf)

    async def write():
        try:
            if cfg._titles_only:
                from . import order_fallback

                require(job and codex_events, "missing title authorization")
                service, task_id = job
                task = service.get(task_id)
                require(
                    task["status"] == "RUNNING"
                    and order_fallback.prompt(service, task).encode() == data,
                    "title scope changed",
                )
            p.stdin.write(data)
            await p.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            p.stdin.close()

    try:
        async with asyncio.timeout(timeout):
            out, err, _, code = await asyncio.gather(
                read(p.stdout, bound),
                read(p.stderr, cfg.max_output_size),
                write(),
                p.wait(),
            )
            return code, out, err
    finally:
        stopped = p.returncode is not None
        if p.returncode is None:
            stop = await asyncio.create_subprocess_exec(
                "/usr/bin/systemctl",
                "--user",
                "stop",
                unit,
                env=env,
                stdout=-3,
                stderr=-3,
            )
            try:
                stopped = (await asyncio.wait_for(stop.wait(), 5)) == 0
            except TimeoutError:
                stop.kill()
                await stop.wait()
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await p.wait()
        if stopped and job and job[0].daemon:
            job[0].db.execute("DELETE FROM units WHERE unit=?", (unit,))


async def offline(
    cfg, files, *, command=None, test=None, readonly=False, metadata=None
):
    if test and cfg._tools is not None:
        # Only the trusted independent test runner can add its configured executable.
        cfg = cfg.model_copy(deep=True)
        executable = Path(test[0]).name
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,62}", executable):
            cfg._tools.append(executable)
    args = base(cfg) + [
        "--ro-bind",
        str(ROOT / "worker/inside.py"),
        "/inside.py",
        "--remount-ro",
        "/",
        "/usr/bin/python3",
        "-I",
        "/inside.py",
    ]
    req = {
        "files": {**files, **(metadata or {})},
        "limit": min(cfg.max_output_size, 16384),
        "readonly": readonly,
    }
    if test:
        req["test"] = test
    else:
        req["command"] = command
    code, out, err = await run(
        cfg,
        args,
        pack(req),
        cfg.max_output_size if test else cfg.bound * 4 + cfg.max_output_size,
        cfg.task_timeout,
    )
    if test:
        return code, clean((out + err).decode(errors="replace"), 4096)
    if code:
        raise Failure("sandbox")
    result = json.loads(out)
    tree = result["files"]
    meta = {k: tree.pop(k) for k in list(tree) if k.startswith(".git/")}
    validate({k[5:]: v for k, v in meta.items()}, cfg.bound)
    validate(tree, cfg.bound)
    return (
        tree,
        meta,
        {"code": int(result["code"]), "output": clean(result["output"], 16384)},
    )


def carrier(cfg, folder, sock, sid):
    model = cfg.model_preferences[0]
    try:
        profile = managed(model)
    except (OSError, ValueError, KeyError):
        raise Failure("auth")
    home = folder / "session"
    home.mkdir(exist_ok=True)
    (folder / "config.toml").write_text(profile)
    args = base(cfg, True) + ["--share-net", "--bind", str(home), "/profile"]
    agent = "isolated-reader" if cfg._static_read else "isolated-developer"
    mounts = {
        KIMI: "/kimi",
        folder / "config.toml": "/profile/config.toml",
        ROOT
        / (
            "worker/reader.json" if cfg._static_read else "worker/mcp.json"
        ): "/profile/mcp.json",
        ROOT / "worker/bridge.py": "/bridge.py",
        ROOT
        / (
            "worker/reader.md" if cfg._static_read else "worker/agent.md"
        ): f"/profile/agents/{agent}.md",
        sock: "/run/workspace.sock",
    }
    args += ["--dir", "/skills"]
    job = job_context.get()
    if job and job[1] and not cfg._static_read:
        from . import context, profiles

        e, i = job
        task = e.task(i)
        frozen = task.get("profile")
        if frozen:
            require(task["model"] == model, "model policy changed")
            p = profiles.stored(e, task["project"], frozen["version"])[1]
            for name, path in context.skill_files(e, p, frozen["selected"]).items():
                mounts[path] = "/skills/" + name + "/SKILL.md"
    mount_managed(args, mounts)
    args += [
        "--remount-ro",
        "/",
        "/kimi",
        "-p",
        "--stdin",
        "--output-format",
        "stream-json",
        "--model",
        model,
        "--skills-dir",
        "/skills",
    ]
    return args + (
        ["--session", sid] if sid and not cfg._static_read else ["--agent", agent]
    )


def parse(out):
    sid = answer = None
    for line in out.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "session.resume_hint":
            sid = event.get("session_id")
        if event.get("role") == "assistant" and not event.get("tool_calls"):
            answer = event.get("content")
            if isinstance(answer, list):
                answer = "".join(
                    x.get("text", "") for x in answer if isinstance(x, dict)
                )
    if not isinstance(answer, str) or not answer:
        raise Failure("invalid_reply")
    if sid and not re.fullmatch("[a-zA-Z0-9_-]{1,128}", sid):
        raise Failure("session")
    try:
        result = json.loads(answer.removeprefix("```json").removesuffix("```").strip())
    except ValueError:
        result = {"summary": clean(answer), "known_issues": ["unstructured reply"]}
    if not isinstance(result, dict):
        raise Failure("invalid_reply")
    # Only the trusted adapter may attach transport usage to a model response.
    result.pop("_usage", None)
    return sid, result


async def invoke(cfg, folder, prompt, sid, execute, provider="kimi"):
    from . import adapters

    lock = asyncio.Lock()
    pending = set()

    async def handle(reader, writer):
        pending.add(asyncio.current_task())
        try:
            obj = json.loads(await reader.readline())
            if cfg._static_read:
                inspection.validate_request(obj)
                cmd = obj
            else:
                cmd = obj["command"]
                require(
                    isinstance(cmd, str) and 0 < len(cmd) <= 32768, "command length"
                )
            async with lock:
                result = await execute(cmd)
            writer.write(pack(result) + b"\n")
            await writer.drain()
        except Exception:  # noqa: BLE001 - do not leak exception data to the worker
            writer.write(b'{"error":"workspace operation refused"}\n')
        finally:
            writer.close()
            pending.discard(asyncio.current_task())

    with tempfile.TemporaryDirectory(dir=cfg.state) as d:
        sock = Path(d) / "w"
        args = (
            adapters.codex_carrier(cfg, sock)
            if provider == "codex"
            else carrier(cfg, folder, sock, sid)
        )
        server = await asyncio.start_unix_server(handle, sock, limit=131072)
        try:
            async with server:
                code, out, err = await run(
                    cfg,
                    args,
                    prompt.encode(),
                    cfg.max_output_size,
                    cfg.task_timeout,
                    codex_events=provider == "codex",
                )
        finally:
            for t in list(pending):
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        if provider == "codex":
            return adapters.codex_result(
                out, exit_code=code, stderr=err, proposal=cfg._proposal
            )
        if code:
            raise classify(err.decode(errors="replace"))
        sid, result = parse(out)
        return sid, result, len(out)


def mount_managed(args, mounts):
    for f in ("credentials", "oauth", "device_id", "region"):
        if (KHOME / f).exists():
            mounts[KHOME / f] = "/profile/" + f
    for f in ("resolv.conf", "ssl/certs", "hosts", "ca-certificates"):
        if Path("/etc/" + f).exists():
            mounts[Path("/etc/" + f)] = "/etc/" + f
    for src, dst in mounts.items():
        # Only the trusted CLI may lock and refresh its original managed OAuth store.
        rw = dst in {"/profile/credentials", "/profile/oauth"}
        require(
            not rw or (src.is_dir() and not src.is_symlink()), "unsafe managed store"
        )
        args += ["--bind" if rw else "--ro-bind", str(src), dst]


async def usage_windows(cfg):
    # No project, workspace bridge, skills, prompts, MCP or persisted CLI session.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "config.toml"
        path.write_text(managed(cfg.model_preferences[0]))
        args = base(cfg, True) + ["--share-net", "--tmpfs", "/profile"]
        mount_managed(
            args,
            {
                KIMI: "/kimi",
                path: "/profile/config.toml",
                ROOT / "worker/quota_screen.py": "/screen.py",
            },
        )
        args += ["--remount-ro", "/", "/usr/bin/python3", "-I", "/screen.py"]
        status, out, _ = await run(cfg, args, b"", 1024, 27)
        if status:
            raise ValueError("usage unavailable")
        return json.loads(out)
