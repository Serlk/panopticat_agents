import argparse
import hashlib
import json
import os
import sys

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
    if not root or not (root / ".git").exists() or (root / ".git").is_symlink():
        return {"decision": "no_repository"}
    from .registry import current

    pid = current(e)
    if pid:
        try:
            if e.project(pid).root == root:
                return {"decision": "allowed", "project": pid, "inherited": True}
        except (ValueError, OSError, RuntimeError):
            pass
    return {
        "decision": "denied"
        if (e.root / ("deny-" + identity(root))).exists()
        else "ask_once"
    }


def main():
    from .engine import Engine, write

    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "strata-allow-registered",
            "strata-deny",
            "p100-allow-registered",
            "local-preview-verified",
            "local-allow-verified",
            "p100-deny",
            "p100-auto-on",
            "p100-auto-off",
            "confirm",
            "rollback",
            "allow",
            "deny",
            "auth-restored",
            "status",
        ],
    )
    parser.add_argument("args", nargs="*")
    ns = parser.parse_args()
    e = Engine(load())
    if ns.action in ("local-preview-verified", "local-allow-verified"):
        from .strata_access import enroll

        for provider in ("strata", "p100"):
            print(
                provider,
                enroll(
                    e,
                    provider,
                    revalidate=True,
                    preview=ns.action == "local-preview-verified",
                ),
            )
        return
    if ns.action in ("p100-auto-on", "p100-auto-off"):
        from .p100_auto import configure

        print(configure(e, ns.action == "p100-auto-on"))
        return
    if ns.action in ("strata-allow-registered", "p100-allow-registered"):
        from .strata_access import enroll

        print(enroll(e, ns.action.split("-")[0]))
        return
    if ns.action in ("strata-deny", "p100-deny"):
        from .registry import current

        pid = current(e)
        require(pid, "unknown project")
        provider = ns.action.split("-")[0]
        with e.transaction():
            e.providers.save(provider + "-root/" + pid, revoked=True)
            e.emit(provider.upper() + "_READ_REVOKED", project=pid, source="local")
        return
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
            (
                (root / ".git").is_dir()
                or (ns.action == "deny" and (root / ".git").is_file())
            )
            and not (root / ".git").is_symlink(),
            "run at plain Git project root",
        )
        key = identity(root)
        with e.lock("config"):
            decision = enrollment(e)
            inherited = decision.get("inherited", False)
            if ns.action == "deny":
                require(
                    inherited or decision["decision"] != "allowed",
                    "remove existing config entry to revoke",
                )
                (e.root / ("deny-" + key)).touch()
                return
            require(
                ns.args and (inherited or decision["decision"] != "allowed"),
                "supply independent test argv or already registered",
            )
            target = decision["project"] if inherited else "p" + key
            require(target != "vehicledemo", "preserve read-only game binding")
            extra = ""
            if inherited:
                p = e.project(target)
                extra = (
                    "providers = "
                    + json.dumps(p.providers)
                    + "\nsafe_only = true\nrequire_user_approval = true\nexclude = "
                    + json.dumps(p.exclude)
                    + "\n"
                )
            text = (
                CONFIG.read_text()
                + f'\n[allowed_projects.{target}]\n{extra}\npath = {json.dumps(str(root))}\nidentity = "{key}"\ntest = {json.dumps(ns.args)}\n'
            )
            tmp = CONFIG.with_suffix(".new")
            tmp.write_text(text)
            load(tmp)
            write(CONFIG.with_suffix(".bak"), CONFIG.read_bytes())
            tmp.replace(CONFIG)
            print("Allowed " + target + ". Run kimi_health to check.")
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
