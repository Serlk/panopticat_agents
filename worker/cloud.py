"""Operator-configured defaults for registered, pinned repositories."""

import os
from pathlib import Path

from pydantic import Field

from . import discovery, git_safe, registry
from .policy import ROOT, Project, require


class Registered(Project):
    # No guessed command can satisfy an independent test policy.
    test: list[str] = Field(default_factory=list)


class Linked(Registered):
    layout: git_safe.Layout

    @property
    def root(self):
        path = Path(self.path)
        marker = path / ".git"
        require(
            path.resolve(strict=True) == path
            and path == self.layout.root
            and marker.is_file()
            and not marker.is_symlink(),
            "linked repository changed",
        )
        return path


def layout(project):
    if isinstance(project, Linked):
        return project.layout
    return git_safe.layout(project.root, project.root)


def home():
    return Path.home()


def _root(e, pid):
    from .admin import identity

    root = registry.verify(e, pid)
    require(not e.archived(pid) and discovery.visible(root, home()), "invalid root")
    for trusted in (e.root, ROOT):
        require(
            not root.is_relative_to(trusted) and not trusted.is_relative_to(root),
            "reserved",
        )
    require(
        all(Path(p.path).expanduser() != root for p in e.cfg.allowed_projects.values()),
        "explicit policy",
    )
    git = root / ".git"
    if git.is_file():
        from .strata_access import resolve as verified_layout

        linked = verified_layout(e, pid)
        require(not os.path.lexists(e.root / ("deny-" + identity(root))), "DENIED")
        return root, {"identity": identity(root), "linked": linked.pin}
    for folder in (root, git, git / "objects", git / "refs"):
        require(
            folder.is_dir()
            and not folder.is_symlink()
            and folder.stat().st_uid == os.getuid(),
            "unsafe repository",
        )
    require(
        (git / "HEAD").is_file()
        and not any(
            os.path.lexists(git / f)
            for f in (
                "commondir",
                "objects/info/alternates",
                "objects/info/http-alternates",
            )
        ),
        "unsupported git layout",
    )
    require(
        not any(
            (git / f).is_symlink()
            for f in ("HEAD", "config", "objects/info", "objects/pack")
        ),
        "linked metadata",
    )
    st = root.stat()
    key = identity(root)
    require(not os.path.lexists(e.root / ("deny-" + key)), "DENIED")
    return root, {"root_id": f"{st.st_dev}:{st.st_ino}", "identity": key}


def bind(e, pid):
    if not e.cfg.registered_cloud_providers or pid in e.cfg.allowed_projects:
        return
    try:
        _, pin = _root(e, pid)
        key = "cloud-root/" + pid
        import json

        if e.db.execute(
            "INSERT OR IGNORE INTO provider_state VALUES(?,?)", (key, json.dumps(pin))
        ).rowcount:
            e.emit("CLOUD_POLICY_BOUND", project=pid, source="local")
    except (ValueError, OSError, RuntimeError):
        return


def exclusions(root, pid):
    exclude = [
        "*.sqlite",
        "*.sqlite3",
        "*.db",
        "*.log",
        "*.ovpn",
        "*.vpn",
        "*.p8",
        "*.jks",
        "*.pem",
        "*.key",
        "*.pfx",
        "*.p12",
        ".env*",
        "*/.env*",
        "*.kdbx",
        "*credentials*",
        "*secrets*",
        "*id_rsa*",
        "*id_ed25519*",
        "*.zip",
        "*.tar*",
        "*.7z",
        "*.rar",
        "*.bak",
    ]
    if pid == "vehicledemo" or root.name.lower() == "vehicledemo":
        exclude += ["game/assets/*", "docs/engine/*", "docs/ENGINE_MAP.md"]
    return exclude


def resolve(e, pid):
    explicit = e.cfg.allowed_projects.get(pid)
    if explicit:
        return explicit, "EXPLICIT"
    if not e.cfg.registered_cloud_providers:
        return None, "NO_GRANT"
    try:
        root, pin = _root(e, pid)
        require(e.providers.read("cloud-root/" + pid) == pin, "unbound")
        exclude = exclusions(root, pid)
        providers = e.cfg.registered_cloud_providers
        if "linked" in pin:
            from . import profiles
            from .strata_access import resolve as verified_layout

            linked = verified_layout(e, pid)
            require(linked.pin == pin["linked"], "changed checkout")
            main = linked.layout.common.parent
            parent = e.db.execute(
                "SELECT id FROM registry WHERE root=?", (str(main),)
            ).fetchone()
            require(
                parent
                and (main / ".git").is_dir()
                and not (main / ".git").is_symlink(),
                "unregistered parent",
            )
            parent_id = parent[0]
            pp = profiles.stored(e, parent_id)[1]
            access = summary(e, parent_id, pp)
            grant = policy(e, parent_id)
            require(
                grant
                and access["allowed"]
                and not pp.local_only
                and pp.lifecycle_stage not in ("ARCHIVED", "PAUSED"),
                "DENIED",
            )
            providers = [
                v
                for v in providers
                if v in access["providers"]
                and all(v in names for names in pp.role_providers.values())
                and all(v in rule.allowed_agents for rule in pp.routing.values())
            ]
            require(providers, "DENIED")
            return Linked(
                layout=linked.layout,
                path=str(root),
                providers=providers,
                identity=pin["identity"],
                safe_only=True,
                require_user_approval=True,
                exclude=sorted(set(exclude + grant.exclude)),
            ), "REGISTERED_DEFAULT"
        return Registered(
            path=str(root),
            providers=providers,
            identity=pin["identity"],
            safe_only=True,
            require_user_approval=True,
            exclude=exclude,
        ), "REGISTERED_DEFAULT"
    except (ValueError, OSError, RuntimeError) as err:
        return None, "DENIED" if str(err) == "DENIED" else "UNAVAILABLE"


def policy(e, pid):
    return resolve(e, pid)[0]


def summary(e, pid, profile, *, history=None):
    from .admin import identity

    p, reason = resolve(e, pid)
    try:
        if e.archived(pid):
            p, reason = None, "ARCHIVED"
        elif p and (
            p.root != registry.verify(e, pid)
            or (p.identity and p.identity != identity(p.root))
        ):
            p, reason = None, "UNAVAILABLE"
    except (ValueError, OSError, RuntimeError):
        p, reason = None, "UNAVAILABLE"
    names = (
        [
            k
            for k in p.providers
            if k not in profile.forbidden_providers
            and (profile.allowed_providers is None or k in profile.allowed_providers)
            and (k != "kimi" or profile.kimi_enabled)
            and (not profile.local_only or k not in ("codex", "kimi"))
        ]
        if p
        else []
    )
    if history is not None and p and names:
        history.projects[pid] = p
    return {
        "allowed": bool(p and names),
        "providers": names,
        "cloud_default": isinstance(p, Registered),
        "cloud_reason": "PROFILE_RESTRICTED" if p and not names else reason,
        "test_configured": bool(p and p.test),
    }
