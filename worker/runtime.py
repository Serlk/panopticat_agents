import asyncio
import json
import os
import re
import signal
import sqlite3
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path

from . import inspection, kimi_diagnostic
from .policy import KHOME, KIMI, ROOT, clean, managed, require
from .store import WriterBusy, bounded_writer, sqlite_full
from .toolset import BASELINE, command
from .trees import digest, pack, validate

job_context = ContextVar("job_context", default=None)
provider_admission = ContextVar("provider_admission", default=None)


class Failure(Exception):
    def __init__(self, reason, until=None):
        self.diagnostic = None
        self.reason = reason
        self.until = until
        super().__init__(reason)


def classify(error):
    # CLI progress may include untrusted source text. Only inspect the terminal
    # diagnostic, plus a trailing numeric Retry-After if the CLI supplied one.
    # Do not let terminal control sequences or an invalid Retry-After line
    # turn structured tool output into evidence of an explicit refusal.
    parts = error.rstrip(" \r\n").rsplit("\n", 2)
    error = parts.pop().strip(" \t")
    delay = None
    if error.lower().startswith("retry-after:"):
        retry = re.fullmatch(r"retry-after:[ \t]*([0-9]{1,7})", error, re.IGNORECASE)
        if not retry or not parts:
            return Failure("cli")
        delay = int(retry[1])
        error = parts[-1].removesuffix("\r")
    if (
        len(error) > 8192
        or error.lstrip().startswith(("{", "[", "$"))
        or any(not c.isprintable() and c != "\t" for c in error)
    ):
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
            return Failure(reason, time.time() + delay if delay is not None else None)
    return Failure("cli")


def base(cfg, carrier=False, *, python_only=False):
    require(
        not python_only or (not carrier and cfg._tools == ["python3"]),
        "invalid driver sandbox",
    )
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
        for name in ["python3"] if python_only else sorted(set(BASELINE + cfg._tools)):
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


async def register_unit(job, unit, admission):
    """Only callers able to revalidate their grants may yield before dispatch."""
    e, owner = job

    def insert():
        e.db.execute("INSERT INTO units VALUES(?,?,?)", (unit, owner, time.time()))

    preflight = None
    if admission is None and (binding := provider_admission.get()):
        expected, admission, preflight = binding
        require(job == expected, "provider owner changed")
    if admission is None:
        insert()
        return
    async with bounded_writer(e, preflight=preflight):
        allowed = admission()
        if allowed:
            insert()
    # The guard can commit invalidation of a stale review without a spawn.
    require(allowed, "admission changed")


async def run(
    cfg,
    argv,
    data,
    bound,
    timeout,
    *,
    codex_events=False,
    stdout_buffer=None,
    admission=None,
):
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
    require(admission is None or (job and job[1]), "missing owner")
    if job and job[1]:
        await register_unit(job, unit, admission)
        if job[0].daemon and os.environ.get("PANOPTICAT_UNIT") == "1":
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
        buf = (
            stdout_buffer
            if stream is p.stdout and stdout_buffer is not None
            else bytearray()
        )
        # Do not stop on reconnect notices. CLI transport fallback shares our deadline.
        watch = job and job[0].daemon and stream is p.stdout and codex_events
        cursor = count = 0
        while chunk := await stream.read(65536):
            if len(buf) + len(chunk) > n:
                if buf is stdout_buffer:
                    buf.extend(chunk[: n - len(buf)])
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

    finished = False
    try:
        async with asyncio.timeout(timeout):
            out, err, _, code = await asyncio.gather(
                read(p.stdout, bound),
                read(p.stderr, cfg.max_output_size),
                write(),
                p.wait(),
            )
            finished = code >= 0
    finally:
        if not finished:
            # Close the launcher first. A transient start racing an earlier
            # stop must not recreate work after we give back its reservation.
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                # Pipes inherited by the cgroup can outlive the launcher.
                try:
                    await asyncio.wait_for(p.wait(), 1)
                except TimeoutError:
                    pass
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
                await asyncio.wait_for(stop.wait(), 5)
            except TimeoutError:
                stop.kill()
                await stop.wait()
        if job and job[1]:
            from . import lab_workloads

            if p.returncode is not None and await lab_workloads.inactive(unit):
                try:
                    async with bounded_writer(job[0]):
                        job[0].db.execute(
                            "DELETE FROM units WHERE unit=? AND task=?", (unit, job[1])
                        )
                except (WriterBusy, sqlite3.Error) as exc:
                    if isinstance(exc, sqlite3.Error) and not sqlite_full(exc):
                        raise
                    # Leave the unit as a fence. Preserve cancellation and
                    # a nonzero exit diagnostic on FULL, never accept success
                    # until retirement has been committed.
                    if finished and (code == 0 or isinstance(exc, WriterBusy)):
                        raise Failure("uncertain") from None
            elif finished:
                raise Failure("uncertain")
    if not finished:
        raise Failure("interrupted")
    return code, out, err


async def offline(
    cfg,
    files,
    *,
    command=None,
    test=None,
    readonly=False,
    metadata=None,
    admission=None,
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
        **({"admission": admission} if admission is not None else {}),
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
    prepared = None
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
            # Mount only verified bytes from the per-invocation private
            # temporary directory, never a mutable catalog path.
            for name, text in context.frozen_text(e, p, frozen, "kimi").items():
                with tempfile.NamedTemporaryFile(dir=sock.parent, delete=False) as copy:
                    copy.write(text.encode())
                mounts[Path(copy.name)] = "/skills/" + name + "/SKILL.md"
            prepared = digest(frozen["selected"])
    mount_managed(args, mounts)
    cfg._skill_copies = prepared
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
        except (ValueError, RecursionError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error" and "role" not in event:
            # Even a successful wrapper exit cannot turn a failed stream into
            # a successful assistant response or a confirmed refusal.
            raise Failure("cli")
        if event.get("type") == "session.resume_hint":
            sid = event.get("session_id")
        if event.get("role") == "assistant" and not event.get("tool_calls"):
            answer = event.get("content")
            if isinstance(answer, list):
                parts = [x.get("text", "") for x in answer if isinstance(x, dict)]
                if not all(isinstance(part, str) for part in parts):
                    raise Failure("invalid_reply")
                answer = "".join(parts)
    if not isinstance(answer, str) or not answer:
        raise Failure("invalid_reply")
    if sid is not None and (
        not isinstance(sid, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,128}", sid)
    ):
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


@contextmanager
def bind_address(path):
    """Linux sockaddr_un has 108 bytes including NUL. Keep the actual mount
    source inside the private attempt folder even when its absolute name
    is too long to pass to bind(). Never expose the fd path to the agent.
    """
    require(path.name in {"w", "m"}, "invalid carrier socket")
    if len(os.fsencode(path)) < 108:
        yield str(path)
        return
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        private = os.fstat(fd)
        require(
            private.st_uid == os.getuid() and not private.st_mode & 0o077,
            "private carrier folder required",
        )
        yield f"/proc/self/fd/{fd}/{path.name}"
    finally:
        os.close(fd)


async def invoke(cfg, folder, prompt, sid, execute, provider="kimi", *, on_usage=None):
    from . import adapters

    lock = asyncio.Lock()
    pending = set()

    bridge = False

    async def handle(reader, writer):
        nonlocal bridge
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
                bridge = True
                result = await execute(cmd)
            writer.write(pack(result) + b"\n")
            await writer.drain()
        except Exception:  # noqa: BLE001 - do not leak exception data to the worker
            writer.write(b'{"error":"workspace operation refused"}\n')
        finally:
            writer.close()
            pending.discard(asyncio.current_task())

    with tempfile.TemporaryDirectory(dir=cfg.state) as d, ExitStack() as stack:
        sock = Path(d) / "w"
        observer = None
        if provider == "codex" and cfg.codex_request_metrics:
            from . import codex_request

            try:
                observer = stack.enter_context(codex_request.Observer(Path(d)))
            except OSError:
                # A missing optional observer must not resubmit a provider request.
                pass
        args = (
            adapters.codex_carrier(
                cfg, sock, **({"observer": True} if observer else {})
            )
            if provider == "codex"
            else carrier(cfg, folder, sock, sid)
        )
        address = stack.enter_context(bind_address(sock))
        server = await asyncio.start_unix_server(handle, address, limit=131072)
        # Reuse the bounded stdout buffer so a timeout can preserve counters
        # from complete records. Never retain partial JSON or the raw response.
        capture = bytearray() if provider == "codex" and on_usage else None
        out = None
        code = None
        try:
            try:
                async with server:
                    code, out, err = await run(
                        cfg,
                        args,
                        prompt.encode(),
                        cfg.max_output_size,
                        cfg.task_timeout,
                        codex_events=provider == "codex",
                        **({"stdout_buffer": capture} if capture is not None else {}),
                    )
            finally:
                for t in list(pending):
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            if provider == "codex":
                response = adapters.codex_result(
                    out, exit_code=code, stderr=err, proposal=cfg._proposal
                )
                if observer:
                    result = response[1]
                    evidence = observer.verify(out, result["_usage"])
                    if evidence:
                        result["_usage"]["request_evidence"] = evidence
                return response
        except BaseException as failure:
            if capture is not None:
                from . import usage

                frame = out if out is not None else capture[: capture.rfind(b"\n") + 1]
                measured = usage.codex_turns(frame, interrupted=code != 0)
                if measured:
                    try:
                        # A valid metered turn may still fail the task's output schema.
                        if observer and code == 0:
                            evidence = observer.verify(frame, measured)
                            if evidence:
                                measured["request_evidence"] = evidence
                        on_usage(measured)
                    except Exception:  # noqa: BLE001 - preserve provider and cancellation semantics
                        failure.add_note("Counter persistence failed")
            raise
        try:
            if code:
                raise classify(err.decode(errors="replace"))
            sid, result = parse(out)
        except Failure as failure:
            # Metadata for the monitor only. Neither pipe supplies a receipt.
            failure.diagnostic = kimi_diagnostic.observe(code, out, err, bridge)
            raise
        # This is the alias on a completed local CLI invocation, not the
        # server model or a count of upstream requests.
        if provider == "kimi" and isinstance(args, list) and args.count("--model") == 1:
            from .usage import ClientModel

            arg = args.index("--model") + 1
            if arg < len(args) and args[arg] == cfg.model_preferences[0]:
                result["_usage"] = {"client_model": ClientModel("CLI", args[arg])}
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
