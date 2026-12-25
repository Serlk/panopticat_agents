"""Runs exclusively inside the offline namespace. Treat its replies as untrusted."""

import base64
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

request = json.load(sys.stdin)
root = Path("/work")
for path, (mode, body) in request["files"].items():
    f = root / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(base64.b64decode(body))
    f.chmod(int(mode[-3:], 8))
if "test" in request:
    os.execvp(request["test"][0], request["test"])
if not Path(".git").exists():
    for args in (
        ["init", "-q"],
        ["add", "-f", "."],
        ["commit", "--allow-empty", "-qm", "isolated base"],
    ):
        subprocess.run(["git", *args], check=True, capture_output=True)
with open("/tmp/output", "w+b") as output:
    p = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-c", request["command"]],
        stdout=output,
        check=False,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    output.seek(0)
    text = output.read(request["limit"]).decode(errors="replace")
files = {}
if not request["readonly"]:
    for f in Path(".").rglob("*"):
        mode = f.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode) or f.stat().st_nlink != 1:
            sys.exit(12)
        files[str(f)] = [
            "100755" if mode & 0o100 else "100644",
            base64.b64encode(f.read_bytes()).decode(),
        ]
print(json.dumps({"code": p.returncode, "output": text, "files": files}))
