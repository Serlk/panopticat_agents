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
                    "filter.",
                    "diff.",
                    "core.attributesfile",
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


def pinned(project):
    from . import cloud, git_safe

    root = project.root
    if isinstance(project, cloud.Registered):
        g = git_safe.Git(cloud.layout(project))
        oid = g.git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
        require(git_safe.HASH.fullmatch(oid), "unsupported revision")
        ref = git_safe.read(g.repo.directory / "HEAD", 1024).strip()
        if ref.startswith(b"ref: refs/heads/"):
            return oid, g.git("symbolic-ref", "HEAD").decode().strip()
        require(ref == oid.encode(), "invalid detached HEAD")
        return oid, "HEAD"
    return head(root), branch(root)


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


def subset(files, paths):
    if not paths:
        return files
    return {
        name: entry
        for name, entry in files.items()
        if any(name == p or name.startswith(p + "/") for p in paths)
    }


def combine(files, visible, new, paths):
    require(len(subset(new, paths)) == len(new), "outside assigned paths")
    return {name: entry for name, entry in files.items() if name not in visible} | new


def snapshot(project, revision, limit, *, omitted=None, scoped=None):
    root = project.root
    from . import cloud, git_safe

    safe = (
        git_safe.Git(cloud.layout(project))
        if isinstance(project, cloud.Registered)
        else None
    )

    def read(*args, data=None):
        if safe:
            return safe.git(*args, data=data, limit=limit + 1024**2)
        return git(root, *args, data=data)

    partial = bool(
        (scoped is not None or safe and project.safe_only and not project.test)
        and omitted is not None
    )

    def skip(name, reason):
        require(len(omitted) < 1000, "snapshot too large")
        omitted[name] = reason

    requests = []
    size = 0
    if scoped:
        # Git pathspecs are literal, not globs. Never enumerate unrelated trees.
        listing = read(
            "--literal-pathspecs",
            "ls-tree",
            "-rlz",
            "--full-tree",
            revision,
            "--",
            *scoped,
        )
        skip("", "outside_scope")
    else:
        listing = read("ls-tree", "-rlz", revision)
    for line in listing.split(b"\0"):
        if not line:
            continue
        meta, name = line.split(b"\t", 1)
        mode, kind, oid, n = meta.decode().split()
        if scoped is not None:
            try:
                name = name.decode()
                pathcheck(name, project.exclude)
            except ValueError:
                # One non-filename sentinel keeps integration fail-closed.
                skip("", "sensitive")
                continue
            if scoped and not any(
                name == p or name.startswith(p + "/") for p in scoped
            ):
                skip("", "outside_scope")
                continue
            if (
                kind != "blob"
                or mode not in ("100644", "100755")
                or int(n) > 8 * 1024**2
            ):
                skip(name, "link" if mode == "120000" else "unsupported")
                continue
        else:
            name = name.decode()
        if name.lower().startswith(RESERVED_SKILLS) or any(
            fnmatchcase(name, p) for p in project.exclude
        ):
            continue
        pathcheck(name)
        # Inherited access permits a partial snapshot only in the worker.
        # Never request the link blob, follow its target or silently omit it
        # during an integration check. Explicit project snapshots stay strict.
        if mode == "120000" and kind == "blob" and partial:
            skip(name, "link")
            continue
        require(mode != "160000", "submodule in snapshot")
        require(kind == "blob" and mode in ("100644", "100755"), "symlink or submodule")
        size += int(n)
        require(
            size <= limit and int(n) <= 8 * 1024**2 and len(requests) < 10000,
            "snapshot too large",
        )
        requests.append((name, mode, oid, int(n)))
    batch = read(
        "cat-file",
        "--batch",
        data=b"".join(oid.encode() + b"\n" for _, _, oid, _ in requests),
    )
    pos = 0
    files = {}
    for name, mode, oid, n in requests:
        end = batch.index(b"\n", pos)
        require(
            batch[pos:end] == f"{oid} blob {n}".encode()
            and batch[end + 1 + n : end + 2 + n] == b"\n",
            "invalid Git batch",
        )
        pos = end + 1
        blob = batch[pos : pos + n]
        pos += n + 1
        if partial and SENSITIVE_PATTERN.search(blob):
            # Reject the entire file before serialization. No excerpt or name
            # from a quarantined path belongs in model context or events.
            skip(name, "sensitive")
            continue
        files[name] = encode(blob, mode)
    require(not omitted or files, "empty filtered snapshot")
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
            env={"GIT_OPTIONAL_LOCKS": "0"},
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
        # Committing the intent may have waited for a different SQLite writer.
        preflight(root, base, ref)
    git(
        root,
        "merge",
        "--ff-only",
        "--no-autostash",
        "--no-overwrite-ignore",
        "--no-edit",
        commit,
    )
    verify_checkout(root, commit, ref, a, b)
    return commit


def verify_checkout(root, commit, ref, a, b):
    require(head(root) == commit and branch(root) == ref, "verify HEAD manually")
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
            require(not f.exists() and not f.is_symlink(), "check deletion manually")


def verify_transition(project, commit, parent, ref, before, after, limit):
    """Observe the expected commit without running a second Git integration."""
    root = project.root
    preflight(root, commit, ref)
    headers = git(root, "cat-file", "commit", commit).split(b"\n\n", 1)[0].splitlines()
    require(
        [h for h in headers if h.startswith(b"parent ")]
        == [b"parent " + parent.encode()],
        "unexpected commit parent",
    )
    require(snapshot(project, commit, limit) == after, "committed tree mismatch")
    verify_checkout(root, commit, ref, before, after)
    preflight(root, commit, ref)
    return transition_witness(root, ref, before, after)


def transition_witness(root, ref, before, after):
    """Detect external writers during the handoff from the Git reader thread."""
    g = root / ".git"
    require(ref.startswith("refs/heads/") and ".." not in ref, "invalid reference")
    paths = [root, g / "HEAD", g / "index", g / ref, g / "packed-refs"]
    paths.extend(root / path for path in changed(before, after))
    result = []
    for path in paths:
        try:
            info = path.lstat()
        except FileNotFoundError:
            result.append(None)
        else:
            result.append((info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size))
    return result
