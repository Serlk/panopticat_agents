"""One disposable local service, two Git roots and one authenticated UI."""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

from worker import local_order

from .centers_browser import serve
from .test_handoffs import draft
from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        await draft(engine)
        with patch.object(local_order, "SOCKET", Path(tmp) / "offline.sock"):
            await serve(engine, ui, "check-handoffs.mjs", ("read", "control"))


if __name__ == "__main__":
    asyncio.run(main())
