"""Offline recovery for the local queue. No OAuth, CLI profiles or session files."""

import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

os.umask(0o077)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from worker.policy import CONFIG, load, require
from worker.store import Store

home = Path.home()
archives = home / ".local/state/panopticat-archives"
archives.mkdir(exist_ok=True, mode=0o700)
stamp = time.strftime("%Y%m%d-%H%M%S")
settings = load()
state = settings.state
query = subprocess.run(
    [
        "systemctl",
        "--user",
        "show",
        "panopticat.service",
        "--property=ActiveState",
        "--value",
    ],
    capture_output=True,
    check=True,
)
require(
    query.stdout.strip() in (b"inactive", b"failed"),
    "run panopticat stop before maintenance",
)
store = Store(settings)
with store.lock("orchestrator"):
    require(
        not any(t["status"] in ("RUNNING", "APPLYING") for t in store.all()),
        "reconcile active work first",
    )
    if sys.argv[1] == "backup":
        target = archives / stamp
        target.mkdir()
        shutil.copyfile(CONFIG, target / "config.toml")
        with sqlite3.connect(target / "state.sqlite") as db:
            store.db.backup(db)
        for t in store.all():
            if t.get("cleaned"):
                continue
            folder = state / t["task_id"]
            out = target / t["task_id"]
            out.mkdir()
            for f in folder.iterdir():
                if (
                    f.is_file()
                    and not f.is_symlink()
                    and f.suffix in (".json", ".base")
                ):
                    shutil.copyfile(f, out / f.name)
        print(target)
    elif sys.argv[1] == "restore-state":
        source = (archives / sys.argv[2]).resolve()
        require(
            source.parent == archives and source.is_dir(), "choose a local backup name"
        )
        require(not any(f.is_symlink() for f in source.rglob("*")), "no symlinks")
        require(
            (source / "config.toml").read_bytes() == CONFIG.read_bytes(),
            "reconcile project permissions and configuration first",
        )
        require(
            sys.stdin.isatty()
            and input("Type the backup name to restore: ") == source.name,
            "cancelled",
        )
        recovered = state.with_name("recover-" + stamp)
        shutil.copytree(source, recovered)
        other = Store(settings.model_copy(update={"workspace_root": str(recovered)}))
        require(
            other.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "invalid database",
        )
        for t in other.all():
            t["sid"] = None
            other.save(t)
        other.db.close()
        store.db.close()
        previous = state.with_name("before-restore-" + stamp)
        state.rename(previous)
        try:
            recovered.rename(state)
        except OSError:
            previous.rename(state)
            raise
        print("Previous state preserved at", previous)
