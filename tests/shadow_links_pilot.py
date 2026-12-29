"""Opt-in local hardware check on disposable task titles. No training or cloud calls."""

import argparse
import asyncio
import json
import math
import os
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from worker import local_order, memory
from worker import semantic_preflight as sp

from .test_experience import persist
from .test_shadow_links import snapshot
from .test_system import fixture

DEVELOPMENT = [
    [
        "Проверить порядок файлов в результатах поиска",
        "Проверить сортировку файлов в поиске",
        "Check search result ordering for files",
        "Проверить расход памяти при импорте файлов",
        "Build a configuration parser",
    ],
    [
        "Recover a failed build after reboot",
        "Resume an interrupted build on restart",
        "Продолжить прерванную сборку после перезапуска",
        "Show the failing test name in the build report",
        "Document the release notes",
    ],
    [
        "Исправить утечку памяти при чтении журнала",
        "Устранить рост RAM при загрузке логов",
        "Fix the memory leak while reading logs",
        "Исправить опечатку в журнале изменений",
        "Сравнить две ревизии",
    ],
    [
        "Добавить тесты истечения сессии",
        "Покрыть тестами завершение сеанса по таймауту",
        "Test for session expiration",
        "Добавить тесты загрузки файлов",
        "Make login form accessible",
    ],
    [
        "Identify slow SQL queries",
        "Find database queries with high latency",
        "Найти медленные запросы в базе данных",
        "Identify slow SSH connections",
        "Merge list entries by key",
    ],
    [
        "Показать число активных задач на доске",
        "Вывести количество выполняемых заданий на канбане",
        "Display running task count on board",
        "Показать номер сборки в окне приложения",
        "Поменять цвет фона доски",
    ],
]

# Predeclared smoke cases only. The first two candidates are paraphrases,
# then a distractor sharing terms, followed by a different objective.
HELD_OUT = [
    [
        "Отменить загрузку файла по нажатию Escape",
        "Прерывать скачивание файла клавишей Esc",
        "Cancel file download when Escape is pressed",
        "Показать размер загружаемого файла",
        "Изменить подпись кнопки входа",
    ],
    [
        "Document the database backup procedure",
        "Write instructions for backing up the database",
        "Описать создание резервной копии базы данных",
        "Document an API for uploading binary attachments",
        "Optimize image thumbnails",
    ],
    [
        "Перезапускать обработчик при потере связи",
        "Заново запустить воркер после разрыва соединения",
        "Restart the worker on connection loss",
        "Показать причину потери связи в уведомлении",
        "Добавить сортировку по имени",
    ],
    [
        "Reduce CPU use on the idle dashboard",
        "Lower processor usage when dashboard is idle",
        "Уменьшить нагрузку на процессор при простое панели",
        "Add CPU temperature to the dashboard",
        "Check YAML validation",
    ],
    [
        "Протестировать импорт пустой таблицы CSV",
        "Проверить чтение CSV без строк",
        "Test importing an empty CSV file",
        "Выгрузить таблицу в CSV",
        "Обновить значок программы",
    ],
    [
        "Prevent duplicate email notifications",
        "Stop sending the same email alert twice",
        "Убрать повторные уведомления по почте",
        "Store user email addresses in contact profiles",
        "Find a slow drawing operation",
    ],
]


async def compare(e, pin, rev, groups):
    async def guard():
        await memory.pre_dispatch(e, "demo", pin, rev, False)

    flat = [text for group in groups for text in group]
    out = {}
    for mode in ("query", "document"):
        vecs = await memory.leased_embed(
            e,
            [
                {"task": mode if i % 5 == 0 else "document", "text": text}
                for i, text in enumerate(flat)
            ],
            scope=("demo", "pilot", mode),
            priority=2,
            guard=guard,
        )
        assert len(vecs) == len(flat)
        links = []
        for start in range(0, len(flat), 5):
            query = memory.unpack(vecs[start])
            terms = sp.atlas.keywords(flat[start])
            group = []
            for n in range(1, 5):
                candidate = flat[start + n]
                row = sp.hint(
                    {"task": flat[start]},
                    {"task": candidate, "task_id": str(n)},
                    sp.lexical(terms, candidate),
                    math.sumprod(query, memory.unpack(vecs[start + n])),
                    mode,
                )
                if row:
                    group.append(row)
            links.append([int(r["task_id"]) for r in sorted(group, key=sp.rank)[:2]])
        out[mode] = {
            "matches": links,
            "positive_hits": sum(n <= 2 for group in links for n in group),
            "negative_hits": sum(n > 2 for group in links for n in group),
            "positives": 2 * len(groups),
            "negatives": 2 * len(groups),
        }
    return out


async def pilot(compare_pairs):
    if os.environ.get("TEST_ISOLATION") != "1" or not local_order.present():
        raise SystemExit("Local NPU and TEST_ISOLATION=1 required")
    with tempfile.TemporaryDirectory() as d:
        e = fixture(Path(d))
        try:
            t, prior, pin, p = await snapshot(e)
            if compare_pairs:
                for name, groups in (
                    ("development", DEVELOPMENT),
                    ("held_out", HELD_OUT),
                ):
                    print(
                        json.dumps(
                            {name: await compare(e, pin, t["base_revision"], groups)}
                        ),
                        flush=True,
                    )
                return
            titles = [
                "Проверить сортировку файлов в поиске",
                "Check search result ordering for files",
                "Проверить расход памяти при импорте файлов",
                "Build a configuration parser",
            ]
            for n, title in enumerate(titles, 1):
                persist(e, prior | {"task_id": f"{n:032x}", "task": title})
            e.db.execute("DELETE FROM jobs WHERE id=?", (prior["task_id"],))
            t["task"] = "Проверить порядок файлов в результатах поиска"
            persist(e, t)
            output = {}
            for stage in ("cold", "warm"):
                started = time.monotonic()
                sp.check(e, t)
                before = len(t["related_reads"])
                interim = time.monotonic()
                live = deepcopy(t)
                await sp.enrich(e, t, live, pin, p)
                elapsed = time.monotonic() - interim
                output[stage] = {
                    "preflight_ms": round((interim - started) * 1000, 2),
                    "before": before,
                    "background_ms": round(elapsed * 1000, 2),
                    "links": [
                        [int(h["task_id"], 16), h["lexical"], h["cosine"], h["source"]]
                        for h in live["related_reads"]
                    ],
                }
            output["accounting"] = [
                dict(row)
                for row in e.db.execute(
                    "SELECT calls,computed,hits,failed FROM semantic_totals WHERE project='demo' AND profile='task-similarity'"
                )
            ]
            assert output["accounting"] == [
                {"calls": 2, "computed": 5, "hits": 5, "failed": 0}
            ]
            assert all(
                len(a.calls) == (1 if a.id == "kimi" else 0)
                for a in e.providers.adapters.values()
            )
            assert e.get(t["task_id"])["status"] == "RUNNING"
            print(json.dumps(output))
        finally:
            await e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-npu", action="store_true", required=True)
    parser.add_argument("--compare-pairs", action="store_true")
    asyncio.run(pilot(parser.parse_args().compare_pairs))
