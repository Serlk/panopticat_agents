"""Read-only operational findings and explicitly scoped routing comparisons."""

import hashlib
import json
import time
from collections.abc import Collection, Iterable, Mapping
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from . import lab_metrics, query_stats
from .policy import SENSITIVE_PATTERN, Strict, require
from .profiles import Category

EVENT_TAIL = 4096
EVENT_DAYS = 30
MIN_REVIEW_COVERAGE = 0.75
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class PolicyVersion(Strict):
    provider: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,30}$")
    model: str
    config_sha256: Digest

    @field_validator("model")
    @classmethod
    def usable_model_label(cls, value):
        require(
            lab_metrics.MODEL_ID.fullmatch(value)
            and value != "UNKNOWN"
            and not value.lower().endswith(".gguf")
            and not SENSITIVE_PATTERN.search(value.encode()),
            "invalid model label",
        )
        return value


class Comparison(Strict):
    version: Literal[1] = 1
    project: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
    category: Category
    complexity: Literal["small", "normal", "large"]
    background: bool = False
    # The caller binds the exact admissible data, time window and matched workload.
    evidence_sha256: Digest
    baseline: PolicyVersion
    challenger: PolicyVersion
    min_outcomes: int = Field(
        default=lab_metrics.MIN_OUTCOMES, ge=lab_metrics.MIN_OUTCOMES
    )

    @model_validator(mode="after")
    def distinct_providers(self):
        require(
            self.baseline.provider != self.challenger.provider,
            "comparison needs distinct providers",
        )
        return self


def count(row, key):
    value = row.get(key)
    return value if type(value) is int and value >= 0 else 0


def outcome(row):
    """Use only the verified acceptance denominator from the lifecycle ledger."""
    keys = ("accepted", "outcome_samples", "tasks", "first_pass", "first_pass_samples")
    values = [row.get(k) for k in keys]
    if not all(type(v) is int and v >= 0 for v in values):
        return None
    accepted, judged, tasks, first_pass, first_pass_judged = values
    if not (first_pass <= accepted <= judged <= tasks and first_pass_judged == judged):
        return None
    low, high = lab_metrics.wilson(accepted, judged)
    return {
        "tasks": tasks,
        "evaluated": judged,
        "accepted": accepted,
        "first_pass": first_pass,
        "quality_interval_95": [low, high],
        "known_tokens": count(row, "known_tokens")
        if count(row, "measured_attempts")
        else None,
        "token_measured_attempts": count(row, "measured_attempts"),
        "attempts": count(row, "attempts"),
    }


def compare(
    manifest: Comparison,
    cohorts: Iterable[Mapping[str, object]],
    *,
    project: str,
    eligible_provider_ids: Collection[str],
) -> dict:
    """Compare two matched historical cohorts without calling or routing a provider."""
    result = {"version": 1, "mode": "SHADOW", "basis": "historical_observational"}
    require(project == manifest.project, "foreign comparison")
    targets = {"baseline": manifest.baseline, "challenger": manifest.challenger}
    if any(policy.provider not in eligible_provider_ids for policy in targets.values()):
        return result | {"decision": "INELIGIBLE"}

    rows = {name: [] for name in targets}
    for row in cohorts:
        if (
            row.get("category") != manifest.category
            or row.get("complexity") != manifest.complexity
            or row.get("background") is not manifest.background
        ):
            continue
        for name, policy in targets.items():
            if (
                row.get("provider") == policy.provider
                and row.get("model") == policy.model
            ):
                rows[name].append(outcome(row))

    result["manifest_sha256"] = hashlib.sha256(
        json.dumps(
            manifest.model_dump(), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    if any(len(match) != 1 or match[0] is None for match in rows.values()):
        return result | {"decision": "UNMATCHED_COHORTS"}

    baseline, challenger = (rows[name][0] for name in targets)
    result |= {"baseline": baseline, "challenger": challenger}
    if any(
        item["evaluated"] < manifest.min_outcomes
        or item["evaluated"] / item["tasks"] < MIN_REVIEW_COVERAGE
        for item in (baseline, challenger)
    ):
        return result | {"decision": "INSUFFICIENT_EVIDENCE"}

    interval_gap = (
        challenger["quality_interval_95"][0] - baseline["quality_interval_95"][1]
    )
    first_pass_no_lower = (
        challenger["first_pass"] * baseline["evaluated"]
        >= baseline["first_pass"] * challenger["evaluated"]
    )
    return result | {
        "decision": "PROPOSE_REPLAY"
        if interval_gap > 0 and first_pass_no_lower
        else "KEEP_BASELINE",
        "acceptance_interval_gap": interval_gap,
        "observed_first_pass_no_lower": first_pass_no_lower,
    }


# Text is fixed on the server. No job title, prompt, file path or event payload
# enters the operator projection.
FINDINGS = {
    "VECTOR_GAPS": (
        "chunks",
        "Заполнение пропусков может изменить порядок выдачи.",
        "Зафиксируйте вопросы до сборки. Нужен рост MRR без ухудшения отдельных позиций в первой пятёрке.",
        "Верните предыдущую версию в разделе «Версии индекса Atlas», пока сохранена копия отката.",
    ),
    "ACKNOWLEDGED_DUPLICATES": (
        "annotations",
        "Схожие карточки могут иметь разные требования.",
        "Проверьте критерии, проект и ревизию для каждой отмеченной пары.",
        "Отмените отметку о сходстве в разделе порядка.",
    ),
    "EXACT_READS_COALESCED": (
        "submissions",
        "Совпадение запроса чтения зависит от области доступа, ревизии и требований.",
        "Сверьте число повторных постановок и устранённых запусков на тестовом проекте.",
        "При подтверждённой потере результатов верните прежнюю обработку повторных постановок.",
    ),
    "VERIFIED_READS_REUSED": (
        "submissions",
        "Отчёт применим только к перечисленным входам. Количество обращений не измеряет экономию токенов.",
        "Сверьте исходную ревизию, хеш входов и независимый вердикт.",
        "Для нового анализа используйте обычный project_delegate в режиме static_read.",
    ),
    "REPEATED_SEARCHES": (
        "queries",
        "Точный повтор запроса иногда выполняется после обновления индекса.",
        "Измерьте задержку и совпадение источников на одинаковой ревизии.",
        "Отключите проверяемое правило повторного использования.",
    ),
    "EMPTY_SEARCHES": (
        "queries",
        "Пустая выдача может соответствовать содержимому проекта.",
        "Проверьте покрытие независимо размеченной выборки.",
        "Верните прежнюю конфигурацию поиска.",
    ),
    "LIMITED_SEARCHES": (
        "queries",
        "Увеличение бюджета может расходовать дополнительное время и контекст.",
        "Сравните покрытие, задержку и размер ответа на тех же запросах.",
        "Верните прежний лимит выборки.",
    ),
    "TIMEOUT_ATTEMPTS": (
        "attempts",
        "Увеличение таймаута способно удерживать рабочий слот дольше.",
        "Сравните причины таймаутов и проверенное качество по категории.",
        "Верните прежний таймаут проекта.",
    ),
    "FAILED_ATTEMPTS": (
        "attempts",
        "Причина сбоя может быть связана с квотой или средой исполнения.",
        "Сопоставьте отказ и результат независимых проверок в рамках одной категории.",
        "Верните прежнюю конфигурацию маршрутизации.",
    ),
    "PROVIDER_HANDOFFS": (
        "handoffs",
        "Часть переключений необходима после отказа провайдера.",
        "Проверьте расход всех попыток и сохранность контрольной точки.",
        "Верните прежнюю цепочку резервных провайдеров.",
    ),
    "REWORKED_TASKS": (
        "tasks",
        "Сокращение ревью может пропустить регрессию.",
        "Сравните долю приёмки с первого раза и результаты тестов.",
        "Верните прежнюю процедуру подготовки задания.",
    ),
}


def recent_observations(e, pid, now):
    since = now - EVENT_DAYS * query_stats.DAY
    (marked,) = e.db.execute(
        """SELECT COUNT(DISTINCT d.digest) FROM order_decisions d
        WHERE d.project=? AND d.at BETWEEN ? AND ? AND d.kind='duplicate'
        AND d.inverse IS NULL
        AND NOT EXISTS (SELECT 1 FROM order_decisions u WHERE u.inverse=d.id)""",
        (pid, since, now),
    ).fetchone()
    coalesced, reused = e.db.execute(
        """SELECT COUNT(*) FILTER(WHERE event_type='TASK_COALESCED'),
                  COUNT(*) FILTER(WHERE event_type='ANALYSIS_REUSED') FROM events
        WHERE event_id > (SELECT coalesce(max(event_id),0) FROM events) - ?
        AND timestamp BETWEEN ? AND ? AND project_id=?
        AND event_type IN ('TASK_COALESCED','ANALYSIS_REUSED') AND source='orchestrator'""",
        (EVENT_TAIL, since, now, pid),
    ).fetchone()
    day = int(now // query_stats.DAY)
    queries, repeats, empty, limited = e.db.execute(
        """WITH patterns AS (
          SELECT tag, sum(n) n, sum(empty) empty, sum(limited) limited
          FROM rag_patterns WHERE project=? AND day BETWEEN ? AND ?
          GROUP BY surface,family,local,tag
        )
        SELECT COALESCE(sum(n),0),
               COALESCE(sum(CASE WHEN length(tag)>0 THEN n-1 END),0),
               COALESCE(sum(empty),0),COALESCE(sum(limited),0)
        FROM patterns""",
        (pid, day - query_stats.WINDOW + 1, day),
    ).fetchone()
    return queries, {
        "ACKNOWLEDGED_DUPLICATES": marked,
        "EXACT_READS_COALESCED": coalesced,
        "VERIFIED_READS_REUSED": reused,
        "REPEATED_SEARCHES": repeats,
        "EMPTY_SEARCHES": empty,
        "LIMITED_SEARCHES": limited,
    }


def report(e, pid, cohorts: Iterable[Mapping[str, object]]) -> dict:
    """Summarize records for one registered project. The caller authorizes visibility."""
    require(
        e.db.execute(
            "SELECT 1 FROM registry WHERE id=? AND archived=0", (pid,)
        ).fetchone(),
        "inactive project",
    )
    from . import index_proposals

    queries, observed = recent_observations(e, pid, time.time())
    coverage = index_proposals.observation(e, pid)
    observed["VECTOR_GAPS"] = coverage["missing"] if coverage else 0
    rows = list(cohorts)

    def total(key):
        return sum(count(row, key) for row in rows)

    observed |= {
        "TIMEOUT_ATTEMPTS": total("timeout_attempts"),
        "FAILED_ATTEMPTS": total("failed_attempts"),
        "PROVIDER_HANDOFFS": total("failovers"),
        "REWORKED_TASKS": total("reworked"),
    }
    findings = [
        {
            "code": code,
            "count": observed[code],
            "unit": unit,
            "stage": "OBSERVED",
            "risk": risk,
            "verification": verification,
            "rollback": rollback,
        }
        for code, (unit, risk, verification, rollback) in FINDINGS.items()
        if observed[code] > 0
    ]
    timed_reviews = total("review_timed")
    context_samples = total("context_attempts")
    return {
        "version": 1,
        "mode": "SHADOW",
        "findings": findings,
        "optimization": coverage,
        "diagnostics": {
            "event_window_days": EVENT_DAYS,
            "global_event_tail_limit": EVENT_TAIL,
            "query_window_utc_days": query_stats.WINDOW,
            "query_samples": queries,
            "attempts": total("attempts"),
            "reported_context_attempts": context_samples,
            "reported_context_bytes": total("known_context_bytes")
            if context_samples
            else None,
            "timed_reviews": timed_reviews,
            "review_wait_seconds": (
                round(
                    sum(
                        row["review_seconds"]
                        for row in rows
                        if count(row, "review_timed")
                    ),
                    3,
                )
                if timed_reviews
                else None
            ),
        },
    }
