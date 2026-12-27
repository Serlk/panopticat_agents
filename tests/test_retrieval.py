"""Small labelled corpus for relevance, abstention, provenance and privacy."""

from unittest.mock import patch

import pytest
from worker import memory, rag, retrieval
from worker.memory_terms import terms

from .test_file_view import commit
from .test_memory import vector
from .test_memory_sources import TABLE, ask, prepare
from .test_system import e as e  # noqa: PLC0414
from .test_system import host, run


def inspect_list(name, content, query):
    records = memory.describe(name, content.encode(), "rev", query)
    listing = retrieval.listing_answer(records, 8)
    return [(c["line"], c["quote"]) for c in listing["citations"]] if listing else []


@pytest.mark.parametrize(
    "query",
    [
        "какие дрезины естьв игре?",
        "Какие дрезины есть в игре?",
        "Перечисли дрезины",
        "покажи все дрезины проекта",
        "что за дрезины бывают в этом проекте?",
        "список дрезин",
    ],
)
def test_same_inventory_different_phrasings(query):
    assert inspect_list("manual.md", TABLE, query) == [(4, "А"), (5, "Б"), (6, "В")]


@pytest.mark.parametrize(
    "query,path,content,want",
    [
        (
            "перечисли модули проекта",
            "guide.md",
            "# Обзор\n## Модули\n- Редактор\n- Консоль\n## Зависимости\n- CUDA",
            [(3, "Редактор"), (4, "Консоль")],
        ),
        (
            "Какие адаптеры поддерживаются?",
            "doc.md",
            "# Адаптеры\n| № | Название | Статус |\n|---|---|---|\n|1|Alpha|готов|\n|2|Beta|планируется|",
            [(4, "Alpha · готов"), (5, "Beta · планируется")],
        ),
        (
            "Which storage drivers are supported?",
            "storage.md",
            "# Storage drivers\n1. WAL\n2. S3\n## Other\n- MySQL",
            [(2, "WAL"), (3, "S3")],
        ),
        (
            "List endpoints",
            "endpoints.csv",
            "name,status\n/api/help,stable\n/api/list,beta",
            [(2, "/api/help · stable"), (3, "/api/list · beta")],
        ),
        (
            "What are the database engines?",
            "index.tsv",
            "version\tdatabase engine\n1\tPostgres",
            [(2, "Postgres")],
        ),
        (
            "List components",
            "items.json",
            '{"components":[{"name":"Window","status":"planned"},{"name":"Menu"}]}',
            [(1, "Window · planned"), (1, "Menu")],
        ),
        (
            "Which plugins are available?",
            "settings.yaml",
            "plugins:\n - ImageIO\n - Codec",
            [(2, "ImageIO"), (3, "Codec")],
        ),
        (
            "Какие форматы есть у нас?",
            "service.toml",
            'форматы = ["zip","tar"]'.replace("форматы", '"форматы"'),
            [(1, "zip"), (1, "tar")],
        ),
        (
            "Список компонентов",
            "test.md",
            "# Компоненты\n~~~md\n- Bad\n~~~\n- Good\n# Архив компонентов\n- Retired",
            [(5, "Good"), (7, "Retired · Архив компонентов")],
        ),
        (
            "List adapters",
            "adapters.md",
            "# Adapters\n| Property | Value |\n|---|---|\n|Speed|42|",
            [],
        ),
        (
            "List adapters",
            "adapters.md",
            "# Adapters\n## Dependencies\n- Unrelated",
            [],
        ),
        ("List plugins", "locales/en.yaml", "plugins:\n - NotAPlugin", []),
        (
            "List plugins",
            "plugins.json",
            '{"plugins":[{"name":"One","password":"fake"}]}',
            [],
        ),
        (
            "List components",
            "guide.md",
            "# Components\n| Name | Info |\n| bad | row |\n| Fake | x |",
            [],
        ),
        (
            "List services",
            "catalog.md",
            "# Services\n- API\n- API\n- Worker",
            [(2, "API"), (4, "Worker")],
        ),
    ],
)
def test_multi_domain(query, path, content, want):
    assert inspect_list(path, content, query) == want


@host
@run
async def test_noisy_inventory_is_stable_and_uses_no_inference(e):
    prepare(e)
    e.cfg.local_order = True
    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=AssertionError),
        patch.object(rag, "generate", side_effect=AssertionError),
    ):
        for req in (
            {"auto_answer": True},
            {"auto_answer": False, "semantic": True},
            {"working": True, "auto_answer": False},
        ):
            report = await ask(e, query="Какие дрезины естьв игре?", **req)
            assert report["answer"]["status"] == "LIST" and report["local_source"]
            assert [(c["quote"], c["line"]) for c in report["answer"]["citations"]] == [
                ("А", 4),
                ("Б", 5),
                ("В", 6),
            ]
            assert report["route"]["strata"] == "SKIPPED"
            assert all(x["path"] == "new.md" for x in report["hits"])
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()
        assert not e.db.execute("SELECT 1 FROM memory_scans").fetchone()


@host
@run
async def test_hard_negatives_and_index_changes(e):
    e.daemon = True
    e.register(e.cwd, "demo")
    path = e.cwd / "guides.md"
    path.write_text("# Модули\n- Наблюдение\n- Экспорт")
    commit(e.cwd)
    q = "какие модули есть в проекте?"
    base = await ask(e, query=q)
    (e.cwd / "locales").mkdir()
    (e.cwd / "locales" / "ru.json").write_text(
        '{"label":"Вернуться к проекту","more":"Модули в проекте"}'
    )
    for i in range(50):
        (e.cwd / f"guide{i}.md").write_text(
            f"# Обзор проекта {i}\nИнструменты есть в проекте.\n- Подмена"
        )
    commit(e.cwd)
    e.cfg.local_order = True

    async def misleading(inputs):
        return [vector() for _ in inputs]

    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=misleading),
        patch.object(rag, "generate", side_effect=AssertionError),
    ):
        after = await ask(e, query=q)
        assert base["revision"] != after["revision"]
        assert base["answer"] == after["answer"] and after["answer"]["status"] == "LIST"
        assert [x["text"] for x in after["hits"]] == ["Наблюдение", "Экспорт"]
        path.write_text("# Справка\nСм. документацию")
        commit(e.cwd)
        missing = await ask(e, query=q)
        assert missing["answer"] == {"status": "INSUFFICIENT"} and missing["hits"] == []
        assert missing["route"]["strata"] == "SKIPPED"
        # A literal filename search must still find a translation.
        assert (await ask(e, query="ru.json"))["hits"][0]["path"] == "locales/ru.json"


@host
@run
async def test_truncation_does_not_claim_completeness(e):
    e.daemon = True
    e.register(e.cwd, "demo")
    (e.cwd / "manual.md").write_text(
        "# Widgets\n" + "\n".join(f"- Widget {n}" for n in range(30))
    )
    commit(e.cwd)
    answer = (await ask(e, query="List widgets"))["answer"]
    assert answer["more"] and len(answer["citations"]) == 8
    assert answer["citations"][-1]["line"] == 9


@pytest.mark.parametrize(
    "query,heading,good,bad",
    [
        (
            "Как настроить сборку?",
            "Сборка",
            "Настроить через build.sh",
            "Настроить сеть",
        ),
        (
            "Почему падает экспорт?",
            "Экспорт",
            "Падает при недоступности диска",
            "Падает при загрузке приложения",
        ),
        (
            "How do I enable WAL?",
            "WAL",
            "Enable in database settings",
            "Enable dark mode",
        ),
    ],
)
def test_section_context_beats_generic_word(query, heading, good, bad):
    rows = [
        {"path": "noise.md", "text": bad},
        {"path": "instructions.md", "text": good, "section": heading},
    ]
    assert retrieval.select_evidence(rows, [0, 1], terms(query), {0: 1, 1: 0})[0] == 1


def test_preserve_exact_filenames_and_avoid_label_confusion():
    assert not terms("api/list.py").question
    assert inspect_list(
        "manual.md",
        "# Plugins\n| Name | Plugin version |\n|---|---|\n| Codec | 2.4 |",
        "List plugins",
    ) == [(4, "Codec")]
    assert inspect_list(
        "manual.md",
        "# Archive\n## Storage drivers\n- Retired\n<!--\n- Hidden\n-->",
        "List storage drivers",
    ) == [(3, "Retired · Archive")]
    assert inspect_list(
        "manual.md", "# Services\n" + "- API\n" * 21 + "- Worker", "List services"
    ) == [(2, "API"), (23, "Worker")]


def test_status_is_cited_at_record_not_unrelated_note():
    records = memory.describe(
        "app.yaml",
        b"plugins:\n - name: A\n   status: planned\nexample: A planned",
        "rev",
        "List plugins",
    )
    answer = retrieval.listing_answer(records, 8)
    assert answer["citations"] == [
        {"path": "app.yaml", "line": 2, "end_line": 3, "quote": "A · planned"}
    ]


def test_common_operation_does_not_substitute_the_subject():
    parsed = terms("Как настроить Redis?")
    candidates = [{"text": "Как настроить Wi-Fi", "path": "network.md"}]
    assert not retrieval.select_evidence(candidates, [0], parsed, {0: 0.98})


@pytest.mark.parametrize(
    "query",
    [
        "сколько в игре дрезин?",
        "Сколько всего типов дрезин в игре",
        "Посчитай разные модули",
        "количество модулей проекта",
        "How many plugins are there?",
        "Count the modules",
    ],
)
def test_count_intent(query):
    parsed = terms(query)
    assert parsed.inventory and parsed.count and not parsed.infer


@pytest.mark.parametrize(
    "query",
    [
        "сколько сил у двигателя тягача?",
        "сколько лошадиных сил и крутящего момента?",
        "сколько ньютонов у машины?",
        "сколько литров в баке?",
        "сколько сил трения?",
        "сколько километров в час?",
        "сколько времени занимает сборка?",
        "How much memory?",
        "How many hours?",
        "сколько весит агрегат?",
        "src/count.py",
        "какие есть плагины?",
    ],
)
def test_count_not_other_numbers(query):
    assert not terms(query).count


@host
@run
async def test_count_is_equivalent_for_launcher_modes(e):
    prepare(e)
    e.cfg.local_order = True
    with (
        patch.object(memory.local_order, "present", return_value=True),
        patch.object(memory, "embed", side_effect=AssertionError),
        patch.object(rag, "generate", side_effect=AssertionError),
    ):
        for semantic in [True, False]:
            result = await ask(
                e,
                query="сколько в игре дрезин?",
                semantic=semantic,
                auto_answer=not semantic,
                auto=not semantic,
            )
            assert result["local_source"] and result["route"]["strata"] == "SKIPPED"
            answer = result["answer"]
            assert answer["count"] == 3 and not answer["partial"] and not answer["more"]
            assert [c["line"] for c in answer["citations"]] == [4, 5, 6]
            assert all("_label" not in hit for hit in result["hits"])
        assert not e.db.execute("SELECT 1 FROM memory_vectors").fetchone()


@host
@run
async def test_count_entities_before_citation_limit_and_preserve_status(e):
    e.daemon = True
    e.register(e.cwd, "demo")
    path = e.cwd / "catalog.md"
    path.write_text(
        "# Plugins\n| Name | Status |\n| --- | --- |\n| Codec | planned |\n| codec | active |\n"
        + "\n".join(f"| Engine {i} | beta |" for i in range(25))
    )
    commit(e.cwd)
    result = await ask(e, query="How many plugins are there?")
    answer = result["answer"]
    assert (
        answer["count"] == 26
        and len(answer["citations"]) == 8
        and answer["more"]
        and not answer["partial"]
    )
    assert answer["citations"][0]["quote"] == "Codec · planned"
    # No answer from a whole inventory to a question with a narrower scope.
    assert (await ask(e, query="How many active plugins?"))["answer"][
        "status"
    ] == "INSUFFICIENT"
    path.write_text("# Plugins\n" + "\n".join(f"- {i}" for i in range(140)))
    commit(e.cwd)
    answer = (await ask(e, query="How many plugins?"))["answer"]
    assert answer["count"] == 128 and answer["partial"]
    path.write_text("# Plugins\nSee configuration elsewhere.")
    commit(e.cwd)
    with patch.object(rag, "generate", side_effect=AssertionError):
        assert (await ask(e, query="How many plugins?"))["answer"] == {
            "status": "INSUFFICIENT"
        }


def test_count_uses_label_not_rendering():
    rows = memory.describe(
        "widgets.csv",
        "Name,Status\nAlpha · Beta,\nAlpha,Beta".encode(),
        "rev",
        "How many widgets?",
    )
    assert retrieval.listing_answer(rows, 8, count=True)["count"] == 2
    assert not terms("Какой запрос вернёт количество плагинов?").count
    for q in ["How many plugins are supported?", "Сколько плагинов реализованы?"]:
        assert not inspect_list("manual.md", "# Plugins и плагины\n- Beta · planned", q)


def test_keyed_catalogs_and_explicit_statements():
    assert inspect_list(
        "config.json",
        '{"plugins":{"rgb":{"title":"RGB"},"pdf":{"version":4}}}',
        "How many plugins?",
    ) == [(1, "RGB"), (1, "pdf")]
    assert inspect_list(
        "config.yaml", "plugins:\n  jpg:\n    enabled: true\n  gif: {}", "list plugins"
    ) == [(2, "jpg"), (4, "gif")]
    assert not inspect_list(
        "config.json", '{"plugins":{"enabled":true}}', "list plugins"
    )
    rows = [
        {"path": "intro.md", "line": i + 1, "text": text}
        for i, text in enumerate(
            [
                "Система содержит 6 модулей",
                "Выпуск 2026 года для модулей",
                "Планируем 9 модулей",
            ]
        )
    ]
    result = retrieval.stated_counts(rows, terms("сколько модулей?"), 8)
    assert [r["line"] for r in result["citations"]] == [1] and "count" not in result
    for text in (
        "Чертежи вагонов 51-123 и 51-124",
        "Вагонов № 81",
        "Версия 3.2 для вагонов",
        "В игре не 3 вагона",
        "Планируем 15 вагонов",
    ):
        assert not retrieval.stated_counts(
            [{"path": "intro.md", "line": 1, "text": text}],
            terms("Сколько вагонов?"),
            8,
        )


@host
@run
async def test_private_catalog_groups(e):
    import hashlib
    import json

    _, p = prepare(e)
    source = e.cwd / "config.json"
    source.write_text(
        '{"registry":{"a":["JPEG",42],"b":["PNG",23],"c":["zip",true,1]}}'
    )
    commit(e.cwd)
    group = {
        "label": "Изображения",
        "aliases": ["плагины", "расширения"],
        "file": "config.json",
        "pins": {"config.json": hashlib.sha256(source.read_bytes()).hexdigest()},
        "key": "registry",
        "title": 0,
        "width": 2,
    }
    manifest = json.loads(p.read_bytes())
    del manifest["files"]
    manifest["groups"] = [
        group,
        dict(group, label="Архивы", aliases=["плагины"], width=3),
    ]
    p = p.with_name("demo.catalogs.json")
    p.write_text(json.dumps(manifest))
    p.chmod(0o600)
    with patch.object(rag, "generate", side_effect=AssertionError):
        report = await ask(e, query="сколько плагинов в проекте?")
        answer = report["answer"]
        assert (
            answer["count"] == 3
            and "Изображения — 2" in answer["text"]
            and "Архивы — 1" in answer["text"]
        )
        assert (await ask(e, query="какие расширения?"))["answer"]["count"] == 2
        assert (await ask(e, query="сколько активных плагинов?"))["answer"][
            "status"
        ] == "INSUFFICIENT"
        p.chmod(0o644)
        assert (await ask(e, query="сколько плагинов?"))["local_stale"]
        p.chmod(0o600)
        source.write_text("{}")
        commit(e.cwd)
        report = await ask(e, query="сколько плагинов?")
        assert report["local_stale"] and report["answer"]["status"] == "INSUFFICIENT"
