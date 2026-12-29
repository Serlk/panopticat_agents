"""Frozen synthetic checks for existing false hits. Separate from owner evaluations."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from worker import atlas, local_order, memory
from worker import rag_compare as rc

from .test_atlas import setup
from .test_file_view import commit
from .test_system import fixture

# Each group contains four answerable questions and four distinct negative controls.
# Include exact, near-topic, single-word, cross-language and lexical-free examples.
DATA = [
    (
        "review.md",
        "The editor compares revisions and highlights deleted paragraphs.",
        "Where are deleted paragraphs highlighted?",
        "Which hotel accepts editor vouchers?",
    ),
    (
        "sound.md",
        "The mixer applies a limiter before the audio leaves the output bus.",
        "Что ограничивает уровень звука на выходе?",
        "How does the mixer detect speech?",
    ),
    (
        "fabric.md",
        "На фабрике изделия маркируются штрихкодом после упаковки.",
        "Когда изделия маркируются штрихкодом?",
        "Где рассчитывают премию за маркировку упаковки?",
    ),
    (
        "water.md",
        "The valve closes if the tank overflows.",
        "What closes on overflow?",
        "Who manufactures the valve?",
    ),
    (
        "accounts.md",
        "A pending invitation expires after seven days.",
        "When does an invitation expire?",
        "Can a calendar invitation include an image?",
    ),
    (
        "monitor.md",
        "На графике нагрузки отображается температура подшипника.",
        "Где показана температура подшипника?",
        "Как задать масштаб графика?",
    ),
    (
        "bundle.md",
        "The packaging step adds translations to an archive.",
        "Where do translations go?",
        "Как восстанавливается архив после сбоя?",
    ),
    (
        "layout.md",
        "The UI places the sidebar on the left in landscape mode.",
        "layout.md",
        "Which keyboard shortcut hides the sidebar?",
    ),
    (
        "tracks.md",
        "Сигнал гаснет при обрыве кабеля.",
        "Что происходит при обрыве кабеля?",
        "Кто согласовывает закупку кабеля?",
    ),
    (
        "mobile.md",
        "The application saves drafts in an encrypted folder.",
        "Где хранятся черновики приложения?",
        "Which folder contains screenshots?",
    ),
    (
        "drawing.md",
        "The pen width is controlled by stylus pressure.",
        "What controls pen width?",
        "How is air pressure measured?",
    ),
    (
        "maze.md",
        "Путь к выходу размечен зелёными стрелками.",
        "Как найти выход из лабиринта?",
        "Как долго светятся стрелки часов?",
    ),
]


async def pilot():
    if not local_order.present():
        raise RuntimeError("no local NPU socket")
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        try:
            setup(e)
            e.cfg.agent_rag = True
            for provider in e.providers.adapters:
                e.providers.save("provider/" + provider, enabled=False)
            for path, text, _, _ in DATA:
                (e.cwd / path).write_text(text)
            commit(e.cwd)
            await atlas.refresh(e, "demo")
            if not await atlas.fill(e, "demo"):
                raise RuntimeError("index not available")
            rev = memory.head(memory.scope(e, "demo", False)[2])
            reports = []
            for i in range(0, len(DATA), 4):
                group = DATA[i : i + 4]
                sample = rc.Sample(
                    revision=rev,
                    epoch=atlas.epoch(e, "demo"),
                    k=3,
                    cases=[
                        rc.Question(query=q, relevance={p: 1}) for p, _, q, _ in group
                    ]
                    + [
                        rc.Question(query=q, relevance={}, no_answer=True)
                        for _, _, _, q in group
                    ],
                )
                reports.append(await rc.run(e, "demo", sample, lambda: None))
            if len({r["snapshot"] for r in reports}) != 1:
                raise RuntimeError("changed index")
            guard = {
                k: sum(r["guard"][k] for r in reports) for k in reports[0]["guard"]
            }
            criterion = (
                guard["lost_relevant"] == 0 and guard["prevented_false_hits"] > 0
            )
            print(
                json.dumps(
                    {
                        "origin": "synthetic-smoke-only",
                        "guard": guard,
                        "criterion_met": criterion,
                        "batches": reports,
                    }
                )
            )
        finally:
            await e.close()
            e.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", required=True, action="store_true")
    parser.parse_args()
    asyncio.run(pilot())
