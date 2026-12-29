"""Authenticated operator UI for a synthetic, completed MCP advisor proposal."""

import asyncio
import tempfile
from pathlib import Path

from .centers_browser import serve
from .test_rag_reference import proposal
from .test_system import fixture


async def main():
    ui = Path(__file__).resolve().parents[2] / "panopticat"
    if not ui.is_dir():
        ui = ui.with_name("ui")
    with tempfile.TemporaryDirectory() as tmp:
        engine = fixture(Path(tmp))
        await proposal(engine)
        await serve(engine, ui, "check-reference.mjs", ("control",))


if __name__ == "__main__":
    asyncio.run(main())
