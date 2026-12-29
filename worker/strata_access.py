"""Explicit, revocable local-only grants. No new cloud or write eligibility."""

import hashlib
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from . import git_safe, registry, trees
from .policy import SENSITIVE_PATTERN, require


@dataclass(frozen=True)
class ReadRoot:
    root: Path
    layout: git_safe.Layout
    pin: str
    exclude: tuple = ()
    providers: tuple = ()
    safe_only: bool = False
    strata_readonly: bool = True
    strata_codex_fallback: bool = False


def resolve(e, pid):
    root = registry.verify(e, pid)
    marker = root / ".git"
    if marker.is_file():
        # A linked checkout must point into another registered repository and back.
        directory = Path(
            os.path.abspath(root / git_safe.pointer(git_safe.read(marker), b"gitdir: "))
        )
        common = directory.parent.parent
        row = e.db.execute(
            "SELECT id FROM registry WHERE root=?", (str(common.parent),)
        ).fetchone()
        require(
            row
            and directory.parent.name == "worktrees"
            and common.name == ".git"
            and registry.verify(e, row[0]) == common.parent,
            "unregistered common Git directory",
        )
        git_safe.contained(directory, common)
        require(
            git_safe.pointer(git_safe.read(directory / "gitdir")) == str(marker),
            "invalid worktree backlink",
        )
        require(
            Path(
                os.path.abspath(
                    directory / git_safe.pointer(git_safe.read(directory / "commondir"))
                )
            )
            == common,
            "invalid worktree common directory",
        )
        require(
            all(
                p.stat().st_uid == os.getuid()
                for p in (root, common, directory, marker)
            ),
            "wrong owner",
        )
        layout = git_safe.Layout(root, directory, common, "linked")
    else:
        require(marker.is_dir(), "plain repository required")
        layout = git_safe.layout(root, root)
    parts = [pid]
    for f in (root, marker, layout.directory, layout.common):
        st = f.lstat()
        parts.append([str(f), st.st_dev, st.st_ino])
    return ReadRoot(root, layout, hashlib.sha256(trees.pack(parts)).hexdigest())


def verified_root(e, pid, access):
    """Independent pre-existing evidence for an owner-requested repin only."""
    from . import cloud
    from .admin import identity

    root = access.root
    if (
        not (root / ".git").is_dir()
        or access.layout.directory != root / ".git"
        or access.layout.common != root / ".git"
    ):
        return False
    grant = e.cfg.allowed_projects.get(pid)
    if grant:
        return (
            grant.root == root
            and bool(grant.identity)
            and grant.identity == identity(root)
        )
    return e.providers.read("cloud-root/" + pid) == cloud._root(e, pid)[1]


def enroll(e, provider="strata", *, revalidate=False, preview=False):
    results = {"granted": 0, "archived": 0, "unavailable": 0}
    require(provider in ("strata", "p100"), "unsupported provider")
    require(provider != "strata" or e.cfg.strata.enabled, "Strata disabled")
    with e.transaction():
        for pid, archived in list(e.db.execute("SELECT id,archived FROM registry")):
            if archived:
                results["archived"] += 1
                continue
            try:
                from .admin import identity
                from .profiles import stored

                p = stored(e, pid)[1]
                require(
                    p.lifecycle_stage != "ARCHIVED"
                    and provider not in p.forbidden_providers
                    and (p.allowed_providers is None or provider in p.allowed_providers)
                    and provider in p.role_providers.get("researcher", [provider]),
                    "profile disallows provider",
                )
                access = resolve(e, pid)
                require(
                    not os.path.lexists(e.root / ("deny-" + identity(access.root))),
                    "denied",
                )
                record = e.providers.read(provider + "-root/" + pid)
                require(not record.get("revoked"), "revoked")
                prior = record.get("pin")
                changed = bool(prior and prior != access.pin)
                other = e.providers.read(
                    ("strata" if provider == "p100" else "p100") + "-root/" + pid
                )
                if revalidate and not prior and not other.get("pin"):
                    # Existing independent pins must not be bypassed just because
                    # both local providers are new to this registration.
                    from . import cloud

                    anchor = e.providers.read("cloud-root/" + pid)
                    if anchor:
                        require(anchor == cloud._root(e, pid)[1], "replaced root")
                if changed or (other.get("pin") and other["pin"] != access.pin):
                    require(
                        revalidate and verified_root(e, pid, access), "replaced root"
                    )
                grant = e.cfg.allowed_projects.get(pid)
                if grant:
                    require(
                        provider != "strata"
                        or "strata_readonly" not in grant.model_fields_set
                        or grant.strata_readonly,
                        "explicit Strata denial",
                    )
                    require(
                        grant.root == access.root
                        and (
                            not grant.identity or identity(grant.root) == grant.identity
                        ),
                        "replaced root",
                    )
            except (OSError, ValueError, RuntimeError):
                results["unavailable"] += 1
                continue
            if changed:
                results["revalidated"] = results.get("revalidated", 0) + 1
            if (not prior or changed) and not preview:
                require(resolve(e, pid).pin == access.pin, "project changed")
                e.providers.save(provider + "-root/" + pid, pin=access.pin)
                e.emit(
                    provider.upper()
                    + ("_READ_REVALIDATED" if changed else "_READ_GRANTED"),
                    project=pid,
                    source="local",
                )
            results["granted"] += 1
    return results


def access(e, pid, shared=None):
    require(e.cfg.strata.enabled, "Strata disabled")
    x = resolve(e, pid)
    row = e.providers.read("strata-root/" + pid)
    grant = e.cfg.allowed_projects.get(pid)
    require(
        not row.get("revoked")
        and (
            row.get("pin") == x.pin
            or (not row.get("pin") and grant and grant.strata_readonly)
            or (
                not row.get("pin")
                and shared
                and shared.root == x.root
                and (not grant or "strata_readonly" not in grant.model_fields_set)
            )
        ),
        "Strata project grant required",
    )
    from . import cloud
    from .admin import identity

    require(not os.path.lexists(e.root / ("deny-" + identity(x.root))), "denied")
    excluded = set(cloud.exclusions(x.root, pid))
    if x.layout.repository_type == "linked":
        main = x.layout.common.parent
        parent = e.db.execute(
            "SELECT id FROM registry WHERE root=?", (str(main),)
        ).fetchone()
        require(
            parent
            and not e.archived(parent[0])
            and not e.providers.read("strata-root/" + parent[0]).get("revoked")
            and not os.path.lexists(e.root / ("deny-" + identity(main))),
            "parent denied",
        )
        parent_id = parent[0]
        from .profiles import stored

        parent_profile = stored(e, parent_id)[1]
        require(
            "strata" not in parent_profile.forbidden_providers
            and (
                parent_profile.allowed_providers is None
                or "strata" in parent_profile.allowed_providers
            )
            and parent_profile.lifecycle_stage not in ("ARCHIVED", "PAUSED")
            and "strata" in parent_profile.role_providers.get("researcher", ["strata"]),
            "parent denied",
        )
        excluded.update(cloud.exclusions(main, parent_id))
        if parent_grant := e.cfg.allowed_projects.get(parent_id):
            require(
                parent_grant.root == main
                and (
                    not parent_grant.identity or parent_grant.identity == identity(main)
                )
                and (
                    parent_grant.strata_readonly
                    or "strata_readonly" not in parent_grant.model_fields_set
                ),
                "invalid parent grant",
            )
            excluded.update(parent_grant.exclude)
    if shared:
        # A Codex handoff is per job. It never writes a persistent grant.
        require(shared.root == x.root, "different handoff root")
        return ReadRoot(
            x.root, x.layout, x.pin, tuple(sorted(excluded.union(shared.exclude)))
        )
    if grant:
        require(
            grant.root == x.root
            and (not grant.identity or identity(grant.root) == grant.identity),
            "wrong project identity",
        )
        return ReadRoot(
            x.root,
            x.layout,
            x.pin,
            tuple(sorted(excluded.union(grant.exclude))),
            tuple(grant.providers),
            grant.safe_only,
            True,
            grant.strata_codex_fallback,
        )
    return ReadRoot(x.root, x.layout, x.pin, tuple(sorted(excluded)))


def revision(x):
    git = git_safe.Git(x.layout)
    oid = git.git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    require(git_safe.HASH.fullmatch(oid), "unsupported revision")
    ref = git_safe.read(x.layout.directory / "HEAD", 1024).strip()
    return oid, (ref[5:].decode() if ref.startswith(b"ref: refs/heads/") else "HEAD")


def index(x, rev, paths):
    # Store immutable Git object references, never the entire working tree.
    require(git_safe.HASH.fullmatch(rev), "invalid revision")
    table = {}
    for path in paths:
        trees.pathcheck(path, x.exclude)
    command = (
        "--literal-pathspecs",
        "ls-tree",
        "-rzl",
        "--full-tree",
        rev,
        "--",
        *paths,
    )
    for record in git_safe.Git(x.layout).git(*command).split(b"\0"):
        if not record:
            continue
        info, raw = record.split(b"\t", 1)
        mode, kind, oid, size = info.decode().split()
        if (
            kind != "blob"
            or mode not in {"100644", "100755"}
            or not git_safe.HASH.fullmatch(oid)
            or int(size) > 1048576
        ):
            continue
        try:
            name = raw.decode()
            trees.pathcheck(name, x.exclude)
        except ValueError:
            continue
        if paths and not any(
            name == prefix or name.startswith(prefix + "/") for prefix in paths
        ):
            continue
        if SENSITIVE_PATTERN.search(raw) or re.search(
            r"(?i)(?:^|/)(?:AGENTS\.md|.*(?:credential|secret|password|\.env|\.vpn|\.ovpn|\.pfx|\.pem|\.key|\.sqlite|\.log|\.db|\.kdbx|\.pgpass|\.netrc|\.auth|\.p12|\.tfstate).*|id_[^/]+|auth\.json|known_hosts|config\.toml|.*\.conf)$",
            name,
        ):
            continue
        table[name] = oid
    require(table, "no eligible text sources")
    return table


def materialize(x, index, cmd, bound):
    args = shlex.split(cmd)
    if cmd.startswith("git ls-files "):
        page = re.match(r"git ls-files -z [|] tail -c [+]([0-9]{1,7}) [|] ", cmd)
        offset = int(page[1]) - 1 if page else 0
        require(0 <= offset <= 1048576, "offset")
        names = "\n".join(sorted(index)) + "\n"
        return {
            "paths.txt": trees.encode(names.encode()[offset : offset + 4096])
        }, "head -c 4096 -- paths.txt"
    if (
        args[:2] == ["tail", "-c"]
        and len(args) == 9
        and args[3] == "--"
        and re.fullmatch(r"[+][0-9]{1,7}", args[2])
        and 1 <= int(args[2]) <= 1048577
        and args[5:] == ["|", "head", "-c", "4096"]
    ):
        args = ["head", "-c", "4096", "--", args[4]]
    require(
        args[:4] == ["head", "-c", "4096", "--"]
        and len(args) == 5
        and args[4] in index,
        "file not in snapshot",
    )
    path = args[4]
    trees.pathcheck(path, x.exclude)
    oid = index[path]
    require(git_safe.HASH.fullmatch(oid), "invalid blob")
    data = git_safe.Git(x.layout).git("cat-file", "blob", oid)
    require(b"\0" not in data and len(data) <= 1048576, "binary or oversized")
    data.decode("utf8")
    validated = trees.validate({path: trees.encode(data)}, bound, x.exclude)
    # Construct the command from validated tokens, never execute a supplied pipeline.
    tokens = shlex.split(cmd)
    if tokens[0] == "tail":
        cmd = f"tail -c {tokens[2]} -- {shlex.quote(path)} | head -c 4096"
    else:
        cmd = "head -c 4096 -- " + shlex.quote(path)
    return validated, cmd
