"""Bounded read-only Git invocation in a credential-free Bubblewrap namespace."""

import contextlib
import os
import re
import selectors
import signal
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .policy import require

TIMEOUT = 6
LIMIT = 2 * 1024**2
HASH = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
REMOTE = re.compile(r"[a-zA-Z0-9._-]{1,64}")
REF = re.compile(r"refs/[\w./-]{1,256}", re.ASCII)


class GitError(ValueError):
    def __init__(self, status):
        self.status = status
        super().__init__(status)


@dataclass(frozen=True)
class Layout:
    root: Path
    directory: Path
    common: Path
    repository_type: str


def contained(path, boundary):
    path = Path(os.path.abspath(path))
    require(
        path.is_relative_to(boundary) and path.resolve(strict=True) == path,
        "outside repository",
    )
    return path


def open_path(path, directory=False):
    """Do not follow symlinks in any path component."""
    fd = os.open("/", os.O_PATH | os.O_DIRECTORY)
    try:
        for index, part in enumerate(path.parts[1:]):
            last = index + 2 == len(path.parts)
            flags = os.O_DIRECTORY if not last or directory else 0
            flags |= os.O_PATH if not last or directory else os.O_RDONLY | os.O_NONBLOCK
            child = os.open(part, flags | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        require(
            stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            "unsupported file",
        )
        return fd
    except BaseException:
        os.close(fd)
        raise


def read(path, size=8192):
    fd = open_path(path)
    with os.fdopen(fd, "rb") as stream:
        return stream.read(size + 1)


def pointer(record, prefix=b""):
    require(record.startswith(prefix) and 0 < len(record) <= 8192, "invalid pointer")
    value = os.fsdecode(
        record.removeprefix(prefix).removesuffix(b"\n").removesuffix(b"\r")
    )
    require(value and "\x00" not in value and value.isprintable(), "invalid pointer")
    return value


def layout(root, boundary):
    root = contained(root, boundary)
    marker = root / ".git"
    if marker.is_dir() and not marker.is_symlink():
        directory, kind = marker, "worktree"
    elif marker.is_file() and not marker.is_symlink():
        directory = contained(root / pointer(read(marker), b"gitdir: "), boundary)
        kind = (
            "submodule"
            if "modules" in directory.relative_to(boundary).parts
            else "linked"
        )
    elif (root / "HEAD").is_file() and (root / "objects").is_dir():
        directory, kind = root, "bare"
    else:
        raise GitError("NOT_GIT")
    common = directory
    try:
        common = contained(directory / pointer(read(directory / "commondir")), boundary)
    except FileNotFoundError:
        if (directory / "commondir").exists():
            raise GitError("BLOCKED")
    require(
        all(path.stat().st_uid == os.geteuid() for path in (root, directory, common)),
        "repository owned by another user",
    )
    require((common / "objects").is_dir(), "missing objects")
    return Layout(root, directory, common, kind)


def safe_remote(url):
    # No userinfo, query, fragment, local URL or repository path. SCP also accepted.
    try:
        if re.match(r"^(?:https?|ssh|git)://", url):
            host = urlsplit(url).hostname
        elif match := re.fullmatch(r"(?:[\w.+-]+@)?([\w.-]+):[^\r\n]+", url):
            host = match[1]
        else:
            return None
        return host if host and re.fullmatch(r"[a-zA-Z0-9.:-]{1,200}", host) else None
    except ValueError:
        return None


def local_config(raw):
    safe = {}
    remotes = {}
    for record in raw.split(b"\0")[:512]:
        key, sep, value = record.partition(b"\n")
        if not sep or len(value) > 1024:
            continue
        key = key.decode(errors="replace")
        value = value.decode(errors="replace")
        if (
            key == "extensions.objectformat"
            and value in {"sha1", "sha256"}
            or key == "extensions.refstorage"
            and value == "reftable"
            or key == "core.filemode"
            and value in {"true", "false"}
        ):
            safe[key] = value
        elif key.startswith("branch.") and key.endswith(".merge"):
            if REF.fullmatch(value) and ".." not in value and key.isprintable():
                safe[key] = value
        elif key.startswith("branch.") and key.endswith(".remote"):
            if (value == "." or REMOTE.fullmatch(value)) and key.isprintable():
                safe[key] = value
        elif match := re.fullmatch(
            r"remote\.([\w.-]{1,64})\.(url|fetch)", key, re.ASCII
        ):
            remote, field = match.groups()
            remotes.setdefault(remote, None)
            if field == "url":
                remotes[remote] = safe_remote(value)
            elif value.lstrip("+") == "refs/heads/*:refs/remotes/" + remote + "/*":
                safe[key] = "+" + value.lstrip("+")
    return safe, remotes


def collect(argv, fds, *, stdin=subprocess.DEVNULL, limit=LIMIT):
    """Read at most LIMIT bytes with a wall deadline even for a rejected repository."""
    try:
        proc = subprocess.Popen(
            argv,
            env={},
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=fds,
        )
    except OSError:
        raise GitError("UNAVAILABLE") from None
    data = bytearray()
    deadline = time.monotonic() + TIMEOUT
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while time.monotonic() < deadline:
                if not selector.select(max(0, deadline - time.monotonic())):
                    break
                chunk = os.read(proc.stdout.fileno(), min(65536, limit + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > limit:
                    raise GitError("OUTPUT_LIMIT")
            else:
                raise GitError("TIMEOUT")
        try:
            code = proc.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise GitError("TIMEOUT") from None
        if code != 0:
            raise GitError("UNAVAILABLE")
        return bytes(data)
    finally:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        proc.stdout.close()


class Git:
    def __init__(self, repo):
        self.repo = repo
        self.settings = None
        self.remotes = {}

    def invoke(self, args, settings=None, mounts=(), *, data=None, limit=LIMIT):
        repo = self.repo
        with contextlib.ExitStack() as stack:
            argv = [
                "/usr/bin/prlimit",
                "--cpu=3:4",
                "--as=536870912:536870912",
                "--",
                "/usr/bin/bwrap",
                "--unshare-all",
                "--unshare-user",
                "--disable-userns",
                "--die-with-parent",
                "--cap-drop",
                "ALL",
                "--clearenv",
                "--dir",
                "/usr/bin",
                "--ro-bind",
                "/usr/bin/git",
                "/usr/bin/git",
                "--ro-bind",
                "/usr/lib",
                "/usr/lib",
                "--symlink",
                "usr/lib",
                "/lib",
                "--symlink",
                "usr/lib",
                "/lib64",
                "--dev",
                "/dev",
                "--dir",
                "/g",
                "--dir",
                "/common",
            ]
            fds = []

            def bind(source, target, directory=False, required=True):
                try:
                    fd = open_path(source, directory)
                except FileNotFoundError:
                    if not required:
                        return False
                    raise
                stack.callback(os.close, fd)
                fds.append(fd)
                argv.extend(("--ro-bind-fd", str(fd), target))
                return True

            def bind_literal(data, target):
                fd = os.memfd_create("git-monitor")
                stack.callback(os.close, fd)
                os.write(fd, data)
                os.lseek(fd, 0, os.SEEK_SET)
                fds.append(fd)
                argv.extend(("--ro-bind-data", str(fd), target))

            for source, target in mounts:
                bind(source, target)
            if settings is not None:
                # Supply synthetic Git metadata. Only a fixed-format config is
                # present during Git's initial repository-format negotiation.
                common_target = "/g" if repo.directory == repo.common else "/common"
                if repo.directory != repo.common:
                    bind_literal(b"/common\n", "/g/commondir")
                extensions = {
                    key: settings[key]
                    for key in ("extensions.objectformat", "extensions.refstorage")
                    if key in settings
                }
                if extensions:
                    format_config = (
                        "[core]\nrepositoryformatversion = 1\n[extensions]\n"
                    )
                    format_config += "".join(
                        f"{key.split('.')[1]} = {value}\n"
                        for key, value in extensions.items()
                    )
                    bind_literal(format_config.encode(), common_target + "/config")
                bind(repo.root, "/work", directory=True)
                bind(
                    repo.common / "objects", common_target + "/objects", directory=True
                )
                try:
                    info = open_path(repo.common / "objects/info", directory=True)
                    os.close(info)
                except FileNotFoundError:
                    pass
                else:
                    # Do not let Git open an alternate object-store path.
                    argv.extend(("--tmpfs", common_target + "/objects/info"))
                for item in ("refs", "reftable", "worktrees"):
                    bind(repo.common / item, common_target + "/" + item, True, False)
                for item in ("packed-refs", "shallow"):
                    bind(repo.common / item, common_target + "/" + item, required=False)
                bind(repo.directory / "HEAD", "/g/HEAD")
                bind(repo.directory / "index", "/g/index", required=False)
                bind(repo.directory / "logs", "/g/logs", True, False)
                argv.extend(
                    (
                        "--setenv",
                        "GIT_DIR",
                        "/g",
                        "--setenv",
                        "GIT_COMMON_DIR",
                        common_target,
                    )
                )
                if repo.repository_type != "bare":
                    argv.extend(
                        ("--setenv", "GIT_WORK_TREE", "/work", "--chdir", "/work")
                    )
            arguments = {
                "PATH": "/usr/bin",
                "HOME": "/empty",
                "LC_ALL": "C",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_ATTR_NOSYSTEM": "1",
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_ALLOW_PROTOCOL": "",
                "GIT_PROTOCOL_FROM_USER": "0",
            }
            for key, value in arguments.items():
                argv.extend(("--setenv", key, value))
            git = ["/usr/bin/git", "--no-pager"]
            if settings is not None:
                values = {
                    "core.bare": "true" if repo.repository_type == "bare" else "false",
                    "core.hooksPath": "/dev/null",
                    "core.fsmonitor": "false",
                    "core.untrackedCache": "false",
                    "core.attributesFile": "/dev/null",
                    "core.excludesFile": "/dev/null",
                    "core.quotePath": "false",
                    **settings,
                }
                for key, value in values.items():
                    git.extend(("-c", key + "=" + value))
            try:
                command = [*argv, "--", *git, *args]
                if data is None:
                    return collect(command, tuple(fds))
                require(
                    args == ("cat-file", "--batch")
                    and len(data) <= 650000
                    and limit <= 132 * 1024**2,
                    "snapshot batch",
                )
                with os.fdopen(os.memfd_create("object-ids"), "w+b") as pipe:
                    pipe.write(data)
                    pipe.seek(0)
                    return collect(command, tuple(fds), stdin=pipe, limit=limit)
            except (OSError, ValueError) as error:
                if isinstance(error, GitError):
                    raise
                raise GitError("BLOCKED") from None

    def config_identity(self):
        fd = open_path(self.repo.common / "config")
        try:
            st = os.fstat(fd)
            return st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns
        finally:
            os.close(fd)

    def load_config(self):
        config = self.repo.common / "config"
        raw = self.invoke(
            [
                "config",
                "--file",
                "/git-config",
                "--null",
                "--no-includes",
                "--list",
            ],
            mounts=((config, "/git-config"),),
        )
        self.settings, self.remotes = local_config(raw)

    def git(self, *args, data=None, limit=LIMIT):
        if self.settings is None:
            self.load_config()
        return self.invoke(args, self.settings, data=data, limit=limit)
