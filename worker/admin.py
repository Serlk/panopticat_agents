import argparse
import hashlib
import json
import os
import sys

from .engine import Engine, write
from .policy import CONFIG, load, managed, require


def identity(root):
    st = (root / ".git").stat()
    return hashlib.sha256(f"{root}:{st.st_dev}:{st.st_ino}".encode()).hexdigest()[:20]


def enrollment(e):
    for k in e.cfg.allowed_projects:
        try:
            e.project(k)
        except (ValueError, OSError):
            continue
        return {"decision": "allowed", "project": k}
    from .registry import boundary

    root = boundary(e, e.cwd)
    if not root or not (root / ".git").is_dir() or (root / ".git").is_symlink():
        return {"decision": "no_repository"}
    return {
        "decision": "denied"
        if (e.root / ("deny-" + identity(root))).exists()
        else "ask_once"
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["confirm", "rollback", "allow", "deny", "auth-restored", "status"],
    )
    parser.add_argument("args", nargs="*")
    ns = parser.parse_args()
    e = Engine(load())
    if ns.action == "status":
        print(enrollment(e), e.availability())
        return
    if ns.action == "auth-restored":
        managed(e.cfg.model_preferences[0])
        e.auth_restored()
        return
    if ns.action in ("allow", "deny"):
        root = e.cwd
        require(
            (root / ".git").is_dir() and not (root / ".git").is_symlink(),
            "run at plain Git project root",
        )
        key = identity(root)
        with e.lock("config"):
            if ns.action == "deny":
                require(
                    enrollment(e)["decision"] != "allowed",
                    "remove existing config entry to revoke",
                )
                (e.root / ("deny-" + key)).touch()
                return
            require(
                ns.args and enrollment(e)["decision"] != "allowed",
                "supply independent test argv or already registered",
            )
            text = (
                CONFIG.read_text()
                + f'\n[allowed_projects.p{key}]\npath = {json.dumps(str(root))}\nidentity = "{key}"\ntest = {json.dumps(ns.args)}\n'
            )
            tmp = CONFIG.with_suffix(".new")
            tmp.write_text(text)
            load(tmp)
            write(CONFIG.with_suffix(".bak"), CONFIG.read_bytes())
            tmp.replace(CONFIG)
            print("Allowed p" + key + ". Run kimi_health to check.")
        return
    require(
        len(ns.args) == 2 and sys.stdin.isatty(),
        "interactive terminal and task_id revision required",
    )
    i, rev = ns.args
    t = e.task(i)
    require(t["approval"] == rev, "revision")
    require(
        input(f"{ns.action} {i} {rev} in {t['root']}? Type {rev[:12]}: ") == rev[:12],
        "cancelled",
    )
    if ns.action == "rollback":
        print(e.apply(i, rev, rollback=True))
    else:
        with e.lock(i):
            t = e.task(i)
            require(
                t["status"] == "APPROVED" and t["approval"] == rev, "approval changed"
            )
            t["confirmed"] = rev
            e.save(t)


if __name__ == "__main__":
    main()
