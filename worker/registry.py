"""Resolve a client by the nearest boundary, never by a supplied project name."""

from pathlib import Path

from .policy import require


def boundary(e, cwd):
    cwd = Path(cwd).resolve(strict=True)
    for root in (cwd, *cwd.parents):
        marker = root / ".git"
        if (
            marker.is_symlink()
            or marker.exists()
            or (root / ".panopticat.toml").exists()
        ):
            return root
        if e.db.execute("SELECT 1 FROM registry WHERE root=?", (str(root),)).fetchone():
            return root
    return None


def current(e, register=False):
    root = boundary(e, e.cwd)
    if not root:
        return None
    row = e.db.execute("SELECT id FROM registry WHERE root=?", (str(root),)).fetchone()
    for pid, p in e.cfg.allowed_projects.items():
        if Path(p.path).expanduser() == root:
            e.project(pid)
            return e.register(root, pid)
    if row:
        return row["id"]
    if register:
        require(not (root / ".git").is_symlink(), "unsafe root")
        return e.register(root, watch=True)
    return None


def session(e, pid, sid):
    if not sid or not pid:
        return
    row = e.db.execute(
        "SELECT project FROM active_sessions WHERE sid=?", (sid,)
    ).fetchone()
    if not row or row[0] != pid:
        e.db.execute("INSERT OR REPLACE INTO active_sessions VALUES(?,?)", (sid, pid))
        e.emit(
            "PROFILE_ACTIVATED",
            project=pid,
            sid=sid,
            source="codex",
            agent="codex-" + sid[:8],
        )


def verify(e, pid):
    row = e.db.execute("SELECT root FROM registry WHERE id=?", (pid,)).fetchone()
    require(row, "unknown project")
    root = Path(row[0])
    require(
        root.resolve(strict=True) == root
        and root.is_dir()
        and not (root / ".git").is_symlink(),
        "invalid root",
    )
    return root


def permit(e, pid):
    try:
        return verify(e, pid) == e.project(pid).root
    except (ValueError, OSError, RuntimeError):
        return False


def migrate(e, old, new):
    from .profiles import dump, parse

    for row in list(e.db.execute("SELECT * FROM profiles WHERE project=?", (old,))):
        profile = parse(row["body"], old)
        profile.project_id = new
        e.db.execute(
            "UPDATE profiles SET project=?,body=? WHERE project=? AND version=?",
            (new, dump(profile), old, row["version"]),
        )
    for table in ("active_sessions", "admissions"):
        e.db.execute(f"UPDATE {table} SET project=? WHERE project=?", (new, old))
