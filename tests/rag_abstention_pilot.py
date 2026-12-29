"""One explicitly requested XDNA run, isolated synthetic corpus, no model training."""

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

from worker import atlas, local_order, memory
from worker import rag_compare as rc

from .test_atlas import setup
from .test_file_view import commit
from .test_system import fixture

# Frozen before first inference. Never estimate deployment quality from these fixtures.
FILES = {
    "queue.md": "# Delivery retries\nAfter a lost acknowledgement the delivery worker uses exponential backoff and jitter.",
    "storage.md": "# Database snapshots\nHot backups of SQLite are created through the online backup interface.",
    "graphics.md": "# Texture atlas\nThe renderer packs normal maps and base color layers into a single sprite sheet.",
    "thermal.md": "# Heat control\nThe controller reduces the clock frequency when the processor temperature reaches 85 degrees.",
    "clock.md": "# Scheduling\nWeekly jobs start at midnight UTC on Monday. Delayed jobs retain their planned time.",
    "paths.md": "# Sandbox\nReject symbolic links and paths outside the allowed root before opening a file.",
}
CALIBRATION = [
    "настройка оптического датчика",
    "text shaping and font fallback",
    "План зарядки электромобиля",
    "how to tune an FM radio",
    "синхронизация аудиодорожек",
    "customer invoice approval",
    "поиск почтовых адресов",
    "wave height at the harbor",
    "устройство планетарной передачи",
    "thermostat battery replacement",
    "восстановление пароля в личном кабинете",
    "filter packets by hostname",
    "переключение раскладки клавиатуры",
    "accelerometer offsets",
    "как настроить сканирование фотографий",
    "Where are completed orders shipped?",
    "как измерить диаметр колеса",
    "map legend translation",
    "преобразование презентации в архив",
]
POSITIVES = [
    ("Как повторяют доставку, если подтверждение не пришло?", "queue.md"),
    ("Где сказано о создании резервных копий базы без остановки?", "storage.md"),
    ("What happens when the CPU overheats?", "thermal.md"),
    ("Что не даёт выйти за пределы разрешённого каталога?", "paths.md"),
]
NEGATIVES = [
    "Чем проверяется целостность скачанных пакетов?",
    "How are deleted rows recovered from the audit journal?",
    "Как меняют цвет освещения ночью?",
    "What is the duration of a leap year?",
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
            for path, text in FILES.items():
                (e.cwd / path).write_text(text)
            commit(e.cwd)
            await atlas.refresh(e, "demo")
            start = time.monotonic()
            count = await atlas.fill(e, "demo")
            elapsed = time.monotonic() - start
            if count <= 0:
                raise RuntimeError("index not available")
            sample = rc.Sample(
                revision=memory.head(memory.scope(e, "demo", False)[2]),
                epoch=atlas.epoch(e, "demo"),
                k=3,
                calibration=CALIBRATION,
                cases=[rc.Question(query=q, relevance={p: 1}) for q, p in POSITIVES]
                + [
                    rc.Question(query=q, relevance={}, no_answer=True)
                    for q in NEGATIVES
                ],
            )
            report = await rc.run(e, "demo", sample, lambda: None)
            result = report["calibration"]
            print(
                json.dumps(
                    {
                        "origin": "synthetic-smoke-only",
                        "encoding_ms": 1000 * elapsed,
                        "criterion_met": result["recovered"] > 0
                        and result["added_false_hits"] == 0
                        and result["wrong_expansions"] == 0,
                        **report,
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
