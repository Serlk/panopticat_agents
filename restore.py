"""Restore only settings unchanged since installation. Keep a reversible archive."""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.umask(0o077)
home = Path.home()
backup = Path(sys.argv[1]).resolve()
if backup.parent != home / ".local/state/kimi-worker-backups":
    raise SystemExit("choose a worker backup")
manifest = json.loads((backup / "manifest.json").read_text())
archive = backup / ("uninstalled-" + time.strftime("%Y%m%d-%H%M%S"))
for name, sha in manifest.items():
    path = home / name
    if (
        not path.resolve().is_relative_to(home)
        or path.is_symlink()
        or hashlib.sha256(path.read_bytes()).hexdigest() != sha
    ):
        raise SystemExit(f"Changed since installation, reconcile first: {name}")
archive.mkdir()
for name in manifest:
    path = home / name
    (archive / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, archive / name)
    if (backup / name).exists():
        shutil.copy2(backup / name, path)
print("Restored settings. Archived installed versions at", archive)
