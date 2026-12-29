"""Measure request arguments and structured MCP results on synthetic Git, without inference."""

import asyncio
import json
import tempfile
from pathlib import Path

from worker import server

from .test_context_delta import chat, seed
from .test_file_view import commit
from .test_system import fixture


def size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


async def pilot():
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            seed(e)
            e.cfg.local_order = False
            for provider in e.providers.adapters:
                e.providers.save("provider/" + provider, enabled=False)
            for i, word in enumerate(
                (
                    "oak",
                    "maple",
                    "ash",
                    "cherry",
                    "birch",
                    "pear",
                    "lemon",
                    "elm",
                    "beech",
                    "apricot",
                    "lime",
                    "cedar",
                    "peach",
                    "fig",
                    "pine",
                    "larch",
                )
            ):
                (e.cwd / f"{word}.py").write_text(
                    f"def inventory_{word}():\n    return {i}\n"
                )
            commit(e.cwd)
            ref = chat(e)
            tool = server.build(e)
            counts = []
            for limit in (1, 4, 8, 16):
                baseline = []
                for mode in ("plain", "diagnostics", "chain", "brief"):
                    receipt = None
                    total = refs = sent = text = 0
                    for index, query in enumerate(
                        ("inventory", "load_bridge", "inventory")
                    ):
                        args = {
                            "action": "context",
                            "query": query,
                            "limit": limit,
                            "semantic": False,
                        }
                        if mode != "plain":
                            opts = {"chat_ref": ref, "level": "standard"}
                            if mode == "brief":
                                opts["brief"] = True
                            if mode in ("chain", "brief") and receipt:
                                opts["previous_receipt"] = receipt
                            args["context_options"] = opts
                        content, report = await tool.call_tool("memory_search", args)
                        assert len(content) == 1 and content[0].type == "text"
                        assert json.loads(content[0].text) == report
                        text += size(args) + len(content[0].text.encode())
                        receipt = report.get("context", {}).get("receipt")
                        matches = report["untrusted_matches"]
                        if mode == "plain":
                            baseline.append(matches)
                        elif mode == "brief" and index == 2:
                            assert not matches and report["context"]["reused"] == len(
                                baseline[0]
                            )
                        elif mode == "chain" and index == 2:
                            assert not matches and report["context"]["coverage"][
                                "reused_references"
                            ] == len(baseline[0])
                        else:
                            assert matches == baseline[index]
                        total += size(args) + size(report)
                        refs += size(matches)
                        sent += len(matches)
                    assert (
                        len(baseline[0]) == limit
                        and baseline[0] == baseline[2]
                        and len(baseline[1]) == 1
                    )
                    counts.append(
                        {
                            "limit": limit,
                            "mode": mode,
                            "reference_count": sent,
                            "reference_bytes": refs,
                            "arguments_and_result_bytes": total,
                            "arguments_and_text_bytes": text,
                        }
                    )
            print(json.dumps(counts))
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    asyncio.run(pilot())
