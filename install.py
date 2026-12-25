"""Install a separate local release. Back up before touching user settings."""

import hashlib
import json
import os
import shutil
import subprocess
import time
import tomllib
from pathlib import Path

os.umask(0o077)
root = Path(__file__).resolve().parent
home = Path.home()
dest = home / ".local/share/kimi-worker"
hooks = home / ".codex/hooks.json"
unit = home / ".config/systemd/user/panopticat.service"
ctl = home / ".local/bin/panopticat"
frontend = home / "Documents/panopticat"
backend = home / "Documents/panopticat_agents"
if not (frontend / "dist/index.html").is_file() or not (backend / ".git").is_dir():
    raise SystemExit("Build frontend and prepare both repositories first")
demo = dest.with_name("kimi-worker-demo")
cfg = home / ".config/kimi-worker/config.toml"
admin = home / ".local/bin/kimi-worker-admin"
codex = home / ".codex/config.toml"
agents = codex.with_name("AGENTS.md")
skills = home / ".agents/skills"
legacy = skills / "use-kimi-code/SKILL.md"
backup = home / ".local/state/kimi-worker-backups" / time.strftime("%Y%m%d-%H%M%S")
sources = [f for f in (root / "skills/codex").glob("*/SKILL.md")]
targets = [skills / f.parent.name / "SKILL.md" for f in sources]
old = tomllib.loads(codex.read_text())
if "kimi-worker" in old.get("mcp_servers", {}) or any(
    x.exists() for x in [dest, demo, cfg, admin, unit, ctl, *targets]
):
    raise SystemExit("Existing installation or name collision. See INSTALL.md.")
before = agents.read_text()
marker = "## Hybrid Agent Orchestration"
if before.count(marker) != 1 or not before.rstrip().endswith(
    "Limit review iterations to three."
):
    raise SystemExit("Review global instructions before merging")
changes = [codex, agents, legacy, *targets, cfg, admin, hooks, unit, ctl]
backup.mkdir(parents=True, mode=0o700)
print("Backup", backup, flush=True)
for path in changes:
    if path.is_symlink():
        raise SystemExit("refusing symlink")
    if path.is_file():
        copy = backup / path.relative_to(home)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
dest.mkdir(mode=0o700, parents=True)
for p in root.iterdir():
    if p.name in {"worker", "tests", "skills", "docs"}:
        shutil.copytree(p, dest / p.name, ignore=shutil.ignore_patterns("__pycache__"))
    elif p.suffix in {".md", ".toml", ".lock", ".py"}:
        shutil.copy2(p, dest / p.name)


shutil.copytree(frontend / "dist", dest / "web")


def run(*a, cwd=dest):
    subprocess.run(a, cwd=cwd, check=True)


run("/usr/bin/uv", "venv", "--offline", ".venv")
run(
    "/usr/bin/uv", "pip", "install", "--offline", "--no-deps", "-r", "requirements.lock"
)
python = dest / ".venv/bin/python"
demo.mkdir(mode=0o700)
(demo / "mathlib.py").write_text("def add(a, b):\n    return a - b\n")
(demo / "test_mathlib.py").write_text(
    "import unittest, mathlib\nclass Test(unittest.TestCase):\n    def test_add(self): self.assertEqual(mathlib.add(2, 1), 3)\n"
)
for args in (
    ["init", "-q", "-b", "main"],
    ["add", "mathlib.py", "test_mathlib.py"],
    [
        "-c",
        "user.name=Demo",
        "-c",
        "user.email=demo@localhost",
        "-c",
        "commit.gpgSign=false",
        "commit",
        "-qm",
        "Synthetic fixture",
    ],
):
    run("/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args, cwd=demo)


def update(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".kimi-new")
    with tmp.open("x") as f:
        f.write(data)
    tmp.replace(path)


st = (demo / ".git").stat()
identity = hashlib.sha256(f"{demo}:{st.st_dev}:{st.st_ino}".encode()).hexdigest()[:20]
update(cfg, (dest / "config.example.toml").read_text() + f'identity = "{identity}"\n')
text = cfg.read_text()
for name, path, test in [
    ("panopticat", frontend, ["node", "check.mjs"]),
    ("panopticat_agents", backend, ["python3", "checks.py"]),
]:
    st = (path / ".git").stat()
    key = hashlib.sha256(f"{path}:{st.st_dev}:{st.st_ino}".encode()).hexdigest()[:20]
    text += f'\n[allowed_projects.{name}]\npath = "~/Documents/{name}"\nidentity = "{key}"\ntest = {json.dumps(test)}\n'
    if name == "panopticat_agents":
        text += "safe_only = true\n"
update(cfg, text)
update(ctl, (root / "panopticat").read_text())
ctl.chmod(0o700)
update(unit, (root / "panopticat.service").read_text())
hookdata = json.loads(hooks.read_text()) if hooks.exists() else {"hooks": {}}
for event in [
    "SessionStart",
    "SessionEnd",
    "UserPromptSubmit",
    "Stop",
    "Interrupt",
    "PreToolUse",
    "PostToolUse",
    "SubagentStart",
    "SubagentStop",
]:
    hookdata["hooks"].setdefault(event, []).append(
        {
            "hooks": [
                {
                    "type": "command",
                    "command": f'/usr/bin/python3 -I "{dest}/observe.py"',
                    "timeout": 3,
                }
            ]
        }
    )
update(hooks, json.dumps(hookdata, indent=2))
update(admin, f'#!/bin/sh\nexec "{python}" -I "{dest}/entry.py" admin "$@"\n')
admin.chmod(0o700)
run(admin, "status", cwd=demo)
for src, path in zip(sources, targets):
    update(path, src.read_text())
update(legacy, (dest / "compatibility.md").read_text())
update(agents, before.split(marker)[0] + (dest / "routing.md").read_text())
run(
    home / ".local/bin/codex",
    "mcp",
    "add",
    "kimi-worker",
    "--",
    python,
    "-I",
    dest / "entry.py",
)
after = tomllib.loads(codex.read_text())
new = after["mcp_servers"].pop("kimi-worker")
if after != old or new["command"] != str(python):
    shutil.copy2(backup / codex.relative_to(home), codex)
    raise SystemExit("Unexpected Codex settings change, restored config")
manifest = {
    str(p.relative_to(home)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in changes
}
(backup / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("Release", dest)
run("systemctl", "--user", "daemon-reload")
run("systemctl", "--user", "start", "panopticat.service")
