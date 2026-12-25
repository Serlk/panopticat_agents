# TOML версии 1

В минимальном профиле используйте идентификатор из project_discover.

```toml
schema_version = 1
project_id = "demo"
project_type = "generic"
```

Схема определена в `worker/profiles.py`. Предел 6000 байт. Неизвестные поля, повторяющиеся ключи, несовпадение идентификатора, неизвестный шаблон и недопустимые типы отклоняются. В версии 0 ключ type мигрирует в project_type. Номер схемы и номер сохранения профиля независимы. Версия 0 в реестре означает отсутствие сохранённого TOML. Редактор нормализует формат и не хранит комментарии.

| Поля | Смысл |
| --- | --- |
| group, component, technology_stack | Логическая группа, компонент и массив меток подтверждённых технологий |
| lifecycle_stage | DISCOVERY, PLANNING, ACTIVE_DEVELOPMENT, TESTING, REVIEW, RELEASE_PREPARATION, MAINTENANCE, PAUSED или ARCHIVED |
| priority, max_kimi_workers, task_timeout_seconds | От −5 до 5, от 1 до 8, от 5 до 7200 с. Дополнительно действуют системные пределы |
| kimi_enabled, codex_role, kimi_role | Выключатель маршрута и роли в контексте. Роли не дают полномочий |
| knowledge, verified_revision | До 32 относительных путей md, rst или txt и полный Git HEAD, на котором они проверены |
| milestones, roadmap, review_checks | Массивы меток этапов, планов и рекомендаций. Для очистки этапов укажите пустой массив |
| tools, safe, require_user_approval | Дополнительные команды из каталога, строгий режим и отдельное подтверждение |
| [resources] | cpu_percent, memory_mb, disk_mb, processes, snapshot_mb в пределах модели Limits |
| [skills] | Массивы codex, kimi и shared |
| [routing.testing] и другие категории | preferred_agent, allowed_agents, fallback_agent, parallelizable, risk_level, required_skills, required_tools, required_review |
| [security] | Неизменные инварианты Guard. Переопределение разрешений запрещено |

Используйте идентификаторы до 63 символов из букв ASCII, цифр, точки, дефиса, подчёркивания и плюса. Начало должно быть буквенно-цифровым. Записывайте общие поля перед секциями TOML.

Порядок вычисления — global.system → global.agent → type → project → task. Системные ограничения, глобальные параметры агента и правила доступа задают верхнюю границу. Шаблон предлагает инструменты, проверки и модули. В профиле можно выбрать команды из доверенного общего каталога шаблонов. У задачи остаётся только подмножество. Лимиты только уменьшаются, safe и require_user_approval можно усилить. Отсутствие значения означает наследование. Каждая категория получает отдельное правило. Явное правило проекта заменяет предпочтение шаблона, зарезервированные роли остаются у Codex.

Вызов `project_profile(action="effective_config")` возвращает values и sources с общими ключами, включая routing.<категория>. Для проверки отдельной задачи передайте restrictions. Они принимают только лимиты, tools, safe и require_user_approval. Приоритет и категория передаются отдельно в job. Результат проверки привязан к действующим политикам, включая настройки очереди на момент исполнения.
