"""Read-only browser on an actual reverted fixture, with no live model calls."""

import asyncio
import os
import tempfile
from pathlib import Path

from .centers_browser import serve
from .test_rollback_recovery import applied
from .test_system import fixture


async def main():
    if os.environ.get("TEST_ISOLATION") != "1":
        raise RuntimeError("requires TEST_ISOLATION=1 with systemd and bubblewrap")
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        engine.register(engine.cwd, "demo")
        key, rev, _ = await applied(engine)
        assert engine.apply(key, rev, rollback=True)["rollback"]
        await serve(engine, ui, "check-rollback.mjs", ("read",))


if __name__ == "__main__":
    asyncio.run(main())
