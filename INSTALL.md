# Установка и обслуживание

Целевая среда — Arch Linux, systemd пользователя и cgroup v2, Bubblewrap, Python 3.14, Git, uv, Node и npm. Сначала установите официальный Kimi Code CLI и войдите через kimi login. Не добавляйте отдельные API-ключи. Используется подготовленная локальная конфигурация Codex с существующими секциями Hybrid Agent Orchestration и Multi-Agent Development Policy. Установщик откажется заменять неизвестный вариант.

1. В соседнем каталоге panopticat выполните `npm ci --ignore-scripts`, затем `npm run build`.
2. В panopticat_agents подготовьте локальный кеш через `uv venv` и `uv pip install -r requirements.lock`. Проверьте `python3 checks.py` и `TEST_ISOLATION=1 .venv/bin/python -m pytest -q`.
3. Из проверенной копии выполните `python3 -I install.py`. Создаётся отдельная установка ~/.local/share/kimi-worker, локальный демон, Skills и запись MCP. Приватный архив предыдущих настроек находится в ~/.local/state/kimi-worker-backups/. Codex следует открыть заново.
4. Выполните `panopticat health` и из установки `.venv/bin/python -m tests.smoke`. Обычные тесты не обращаются к модели. Отдельная команда `.venv/bin/python -m tests.e2e` тратит квоту и использует одноразовый проект.

## Запуск

`panopticat start`, `panopticat stop`, `panopticat restart`, `panopticat status`, `panopticat health`, `panopticat open`. Автозапуск по желанию через `panopticat enable`, отключение через `panopticat disable`. Без автозапуска после следующего входа выполните start.

## Обновление и резервная копия

Встроенная команда `panopticat backup` сохраняет конфигурацию, SQLite и снимки после остановки службы. Восстановление — `panopticat restore-state ИМЯ_КОПИИ` с подтверждением в терминале. Конфигурация должна совпадать. История Project Profiles входит в SQLite. Пользовательские profile-skills, профили CLI, авторизация, сессии CLI и журналы в эту копию не входят. Для полной копии настроек действуйте отдельно.

Дождитесь окончания работ. Остановите службу. Сохраните приватно каталоги ~/.local/state/kimi-worker, ~/.config/kimi-worker, ~/.local/share/kimi-worker, ~/.local/state/kimi-worker-backups и файлы настройки Codex. Не помещайте их в Git. Для восстановления остановите службу, переместите текущее состояние в отдельный архив и верните проверенные копии по исходным путям с правами владельца. Не переносите OAuth. Для новой установки войдите официально.

Обновляйте CLI штатно. Проверьте версии, tests.smoke, tests.probe и тесты с изоляцией. Для обновления кода замените после ревью только каталог worker и соответствующие файлы entry.py, observe.py из исходников, web из dist и обновлённые Skills. Зависимости устанавливайте из проверенного lock-файла. Проверьте совместимость схемы SQLite перед заменой. Выполните restart и повторите smoke. Не запускайте install.py поверх существующей установки.

## Полная отмена

Отключите автозапуск, если его включали, и остановите сервис. Из panopticat_agents выполните `python3 -I restore.py ~/.local/state/kimi-worker-backups/ИМЯ_АРХИВА`. Скрипт проверяет контрольные суммы установленных файлов, архивирует их и возвращает прежние настройки Codex, Hooks и Skills. При несовпадении сравните изменения вручную, не теряя последующие настройки. Уберите добавленную таблицу mcp_servers.kimi-worker и обработчики observe.py при ручном восстановлении. Выполните `systemctl --user daemon-reload`. Переместите в приватный архив каталоги установки, состояния, конфигурации и тестовый репозиторий ~/.local/share/kimi-worker-demo. Сами рабочие проекты остаются на месте. Откройте Codex заново. Полное удаление архивов выполняйте только после проверки восстановления.
