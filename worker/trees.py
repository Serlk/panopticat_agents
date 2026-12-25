"""Canonical snapshots. Untrusted filesystem data is never extracted on the host."""

import base64
import hashlib
import json
import subprocess
import tempfile
from fnmatch import fnmatchcase
from pathlib import Path

from .policy import SENSITIVE_PATTERN, require


def git(root, *args, data=None, env=None):
    cmd = [
        "/usr/bin/git",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "-c",
        "commit.gpgSign=false",
        "-c",
        "core.pager=cat",
        "-c",
        "merge.autoStash=false",
        *args,
    ]
    p = subprocess.run(
        cmd,
        cwd=root,
        env={
            "PATH": "/usr/bin",
            "HOME": "/nonexistent",
            "GIT_COMMITTER_NAME": "Codex Review",
            "GIT_COMMITTER_EMAIL": "review@localhost",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_ALLOW_PROTOCOL": "",
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
            **(env or {}),
        },
        input=data or b"",
        capture_output=True,
        timeout=45,
        check=False,
    )
    require(p.returncode == 0, "git operation refused: " + args[0])
    return p.stdout


def check_config(root):
    keys = (
        git(root, "config", "--local", "--no-includes", "--name-only", "--list")
        .decode()
        .lower()
        .splitlines()
    )
    require(
        not any(
            k.startswith(
                (
                    "include.",
                    "includeif.",
                    "core.worktree",
                    "extensions.partialclone",
                    "extensions.worktreeconfig",
                )
            )
            or k.endswith(".promisor")
            for k in keys
        ),
        "unsupported Git config",
    )


def head(root):
    check_config(root)
    return git(root, "rev-parse", "--verify", "HEAD").decode().strip()


def branch(root):
    return git(root, "symbolic-ref", "HEAD").decode().strip()


RESERVED_SKILLS = (
    "skills/codex/",
    "skills/kimi/",
    ".agents/skills/",
    ".codex/skills/",
    ".kimi/skills/",
)


def pathcheck(name, exclude=()):
    require(
        isinstance(name, str)
        and not name.lower().startswith(RESERVED_SKILLS)
        and 0 < len(name) <= 512
        and name.isprintable()
        and "\\" not in name
        and not name.startswith("-"),
        "unsafe path",
    )
    for x in name.lower().split("/"):
        require(
            x
            not in {
                "",
                ".",
                "..",
                ".git",
                ".ssh",
                ".gnupg",
                ".aws",
                ".codex",
                ".agents",
                ".kimi",
                ".kimi-code",
                ".env",
                "credentials",
                "id_rsa",
                "id_ed25519",
                ".netrc",
                ".npmrc",
                ".pypirc",
                ".gitmodules",
                ".docker",
                ".kube",
            }
            and not x.startswith(".env.")
            and not x.endswith((".pem", ".key", ".p12", ".pfx", ".kdbx")),
            "sensitive or reserved path",
        )
    require(not any(fnmatchcase(name, p) for p in exclude), "excluded path")


def encode(data, mode="100644"):
    return [mode, base64.b64encode(data).decode()]


def raw(entry):
    return base64.b64decode(entry[1], validate=True)


def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def digest(files):
    return hashlib.sha256(pack(files)).hexdigest()


def validate(files, limit, exclude=()):
    require(
        isinstance(files, dict)
        and len(files) <= 10000
        and len(pack(files)) <= limit * 2,
        "snapshot size",
    )
    total = 0
    for name, e in files.items():
        pathcheck(name, exclude)
        require(
            isinstance(e, list) and len(e) == 2 and e[0] in ("100644", "100755"),
            "symlink or unsupported file",
        )
        require(
            not any(str(p) in files for p in Path(name).parents),
            "file directory collision",
        )
        b = raw(e)
        total += len(b)
        require(total <= limit and len(b) <= 8 * 1024**2, "snapshot too large")
        require(not SENSITIVE_PATTERN.search(b), "possible secret in snapshot")
    return files


def snapshot(project, revision, limit):
    root = project.root
    requests = []
    size = 0
    for line in git(root, "ls-tree", "-rlz", revision).split(b"\0"):
        if not line:
            continue
        meta, name = line.split(b"\t", 1)
        mode, kind, oid, n = meta.decode().split()
        name = name.decode()
        if name.lower().startswith(RESERVED_SKILLS) or any(
            fnmatchcase(name, p) for p in project.exclude
        ):
            continue
        pathcheck(name)
        require(kind == "blob" and mode in ("100644", "100755"), "symlink or submodule")
        size += int(n)
        require(
            size <= limit and int(n) <= 8 * 1024**2 and len(requests) < 10000,
            "snapshot too large",
        )
        requests.append((name, mode, oid, int(n)))
    batch = git(
        root,
        "cat-file",
        "--batch",
        data=b"".join(oid.encode() + b"\n" for _, _, oid, _ in requests),
    )
    pos = 0
    files = {}
    for name, mode, oid, n in requests:
        pos = batch.index(b"\n", pos) + 1
        files[name] = encode(batch[pos : pos + n], mode)
        pos += n + 1
    return validate(files, limit, project.exclude)


def changed(a, b):
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def review(a, b):
    import difflib

    for k in changed(a, b):
        old, new = a.get(k), b.get(k)
        yield f"file {json.dumps(k)} {old[0] if old else '-'} -> {new[0] if new else '-'}\n"
        x, y = raw(old) if old else b"", raw(new) if new else b""
        if x == y:
            continue
        try:
            if b"\0" in x + y or len(x) + len(y) > 256000:
                raise ValueError()
            before, after = x.decode(), y.decode()
            if len(before.splitlines()) + len(after.splitlines()) > 6000:
                raise ValueError()
        except ValueError:
            for label, e in (("old", old), ("new", new)):
                if e:
                    yield label + " base64 " + e[1] + "\n"
        else:
            for line in difflib.unified_diff(
                before.splitlines(True), after.splitlines(True), "a/" + k, "b/" + k
            ):
                yield (
                    line
                    if line.endswith("\n")
                    else line + "\n\\ No newline at end of file\n"
                )


def preflight(root, base, ref):
    require(head(root) == base and branch(root) == ref, "branch or base changed")
    g = root / ".git"
    require(
        not any(
            (g / n).exists()
            for n in (
                "MERGE_HEAD",
                "rebase-apply",
                "rebase-merge",
                "CHERRY_PICK_HEAD",
                "REVERT_HEAD",
                "index.lock",
                "sequencer",
                "BISECT_LOG",
                "info/attributes",
            )
        ),
        "operation in progress or attributes",
    )
    keys = (
        git(root, "config", "--local", "--name-only", "--list")
        .decode()
        .lower()
        .splitlines()
    )
    require(
        not any(
            k.startswith(
                (
                    "filter.",
                    "include.",
                    "includeif.",
                    "core.worktree",
                    "core.sparsecheckout",
                    "core.autocrlf",
                    "core.attributesfile",
                    "submodule.",
                    "merge.",
                )
            )
            for k in keys
        ),
        "unsupported git configuration",
    )
    require(
        all(
            x.startswith(b"H ") for x in git(root, "ls-files", "-vz").split(b"\0") if x
        ),
        "special index flags",
    )
    require(
        not git(
            root,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ),
        "dirty worktree",
    )


def integrate(project, base, ref, a, b, limit, subject, pending=None):
    root = project.root
    preflight(root, base, ref)
    require(
        snapshot(project, base, limit) == a and a != b, "base mismatch or empty change"
    )
    validate(b, limit, project.exclude)
    require(
        not any(
            k.split(b"/")[-1] == b".gitattributes"
            for k in git(root, "ls-tree", "-rz", "--name-only", base).split(b"\0")
        ),
        "checkout attributes unsupported",
    )
    for k in changed(a, b):
        f = root / k
        require(f.resolve() == f and not f.is_symlink(), "unsafe checkout")
        require(
            not any(
                (d / ".gitattributes").exists()
                for d in f.parents
                if d.is_relative_to(root)
            ),
            "checkout attributes",
        )
        if k not in a:
            require(not f.exists(), "untracked or ignored collision")
        else:
            require(
                f.is_file()
                and f.read_bytes() == raw(a[k])
                and bool(f.stat().st_mode & 0o100) == (a[k][0] == "100755"),
                "working file changed",
            )
    with tempfile.TemporaryDirectory() as d:
        env = {
            "GIT_INDEX_FILE": d + "/index",
            "GIT_AUTHOR_NAME": "Codex Review",
            "GIT_AUTHOR_EMAIL": "review@localhost",
            "GIT_COMMITTER_NAME": "Codex Review",
            "GIT_COMMITTER_EMAIL": "review@localhost",
        }
        git(root, "read-tree", base, env=env)
        for k in changed(a, b):
            require(
                Path(k).name
                not in {".gitattributes", ".gitignore", "AGENTS.md", "CLAUDE.md"},
                "policy file requires manual review",
            )
            if k not in b:
                git(root, "update-index", "--force-remove", "--", k, env=env)
            else:
                oid = (
                    git(
                        root,
                        "hash-object",
                        "-w",
                        "--no-filters",
                        "--stdin",
                        data=raw(b[k]),
                    )
                    .decode()
                    .strip()
                )
                git(
                    root,
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    b[k][0],
                    oid,
                    k,
                    env=env,
                )
        tree = git(root, "write-tree", env=env).decode().strip()
        commit = (
            git(root, "commit-tree", tree, "-p", base, "-m", subject, env=env)
            .decode()
            .strip()
        )
    require(snapshot(project, commit, limit) == b, "generated tree mismatch")
    preflight(root, base, ref)
    if pending:
        pending(commit)
    git(
        root,
        "merge",
        "--ff-only",
        "--no-autostash",
        "--no-overwrite-ignore",
        "--no-edit",
        commit,
    )
    require(head(root) == commit, "verify HEAD manually")
    for k in changed(a, b):
        f = root / k
        require(f.resolve() == f, "unexpected link")
        if k in b:
            require(
                f.is_file()
                and f.read_bytes() == raw(b[k])
                and bool(f.stat().st_mode & 0o100) == (b[k][0] == "100755"),
                "check checkout manually",
            )
        else:
            require(not f.exists(), "check deletion manually")
    return commit
