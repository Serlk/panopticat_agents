"""Explicit offline registration in a local instance, without changing cloud access."""

import argparse
import os
from pathlib import Path

from worker.engine import Engine
from worker.game_map import register
from worker.policy import ROOT, load, require


def local(state):
    cfg = load(ROOT / "config.example.toml")
    cfg.allowed_projects = {}
    cfg.workspace_root = str(Path(state).resolve())
    require(
        cfg.state != Path.home() / ".local/state/kimi-worker",
        "use a separate local instance",
    )
    return Engine(cfg)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--state", type=Path)
    cli.add_argument("--map-sha256", required=True)
    cli.add_argument("--documents", action="store_true")
    cli.add_argument("--preview", action="store_true")
    cli.add_argument("--installed", action="store_true")
    args = cli.parse_args()
    require(
        bool(args.state) != args.installed,
        "choose an isolated state or the installed service",
    )
    engine = Engine(load()) if args.installed else local(args.state)
    with engine.lock("orchestrator"):
        rev = register(
            engine,
            args.root,
            args.map_sha256,
            documents=args.documents,
            preview=args.preview,
        )
        print("VEHICLEDEMO · WATCH · snapshot", rev)
