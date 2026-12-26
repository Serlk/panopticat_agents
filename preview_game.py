"""Private, read-only browser preview. No scheduling, model clients, or production state."""

import argparse
import asyncio
import os
import sys
import tempfile
from pathlib import Path

import uvicorn

from register_game import local
from worker import center
from worker.game_map import binding
from worker.policy import require


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--ui", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    require((args.ui / "dist/index.html").is_file(), "build UI first")
    source = local(args.state)
    require(binding(source), "missing registration")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        e = local(root / "state")
        source.db.backup(e.db)
        source.db.close()
        if args.check:
            sample = root / "control-fixture"
            sample.mkdir()
            e.register(sample, "control", watch=True)
        app = center.app_for(e, args.ui / "dist")
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=0 if args.check else 8766,
                access_log=False,
                log_level="error",
                proxy_headers=False,
                timeout_graceful_shutdown=2,
            )
        )
        runner = asyncio.create_task(server.serve())
        try:
            while not server.started:
                if runner.done():
                    return await runner
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            if args.check:
                args.check.mkdir(exist_ok=True, parents=True)
                proc = await asyncio.create_subprocess_exec(
                    "node",
                    "check-game.mjs",
                    str(port),
                    str(args.check.resolve()),
                    cwd=args.ui,
                    stdout=-1,
                )
                try:
                    code = (
                        (await asyncio.wait_for(proc.stdout.readline(), 25))
                        .decode()
                        .strip()
                    )
                    e.pair({"code": code, "role": "read"})
                    output = await asyncio.wait_for(proc.communicate(), 100)
                    print(output[0].decode())
                    require(proc.returncode == 0, "browser test")
                finally:
                    if proc.returncode is None:
                        proc.terminate()
                        await proc.wait()
            else:
                print(
                    center.ORIGIN,
                    "· Enter the code in THIS terminal. Do not run panopticat pair.",
                )
                loop = asyncio.get_running_loop()

                def pair():
                    code = sys.stdin.readline()
                    if not code:
                        loop.remove_reader(sys.stdin)
                        return
                    try:
                        e.pair({"code": code.strip(), "role": "read"})
                        print("Read-only browser connected")
                    except ValueError:
                        print("Invalid code")

                loop.add_reader(sys.stdin, pair)
                await runner
        finally:
            server.should_exit = True
            await runner
            e.db.close()


if __name__ == "__main__":
    os.umask(0o077)
    asyncio.run(main())
