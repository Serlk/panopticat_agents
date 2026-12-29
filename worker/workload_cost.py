"""Non-additive view of the existing attempt ledger, partitioned by job purpose."""

import re

from . import lab_lifecycle, usage

REVIEW_ROLES = frozenset({"code_reviewer", "security_reviewer"})
DIGEST = re.compile("[a-f0-9]{64}")


def digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def source(job):
    """Use dispatch metadata only. Never infer work from its title or acceptance."""
    link = job.get("advisory")
    triage = job.get("triage")
    order = job.get("order_digest")
    sample = job.get("rag_sample")
    review = job.get("role") in REVIEW_ROLES
    board = order is not None or sample is not None
    if sum((link is not None, triage is not None, board)) > 1 or (
        review and (board or triage is not None)
    ):
        return "UNKNOWN"
    if link is not None:
        if not (
            isinstance(link, dict)
            and isinstance(link.get("source"), str)
            and re.fullmatch("[a-f0-9]{32}", link["source"])
            and digest(link.get("digest"))
        ):
            return "UNKNOWN"
        if "analysis" in link:
            return "ANALYSIS_REVIEW" if digest(link["analysis"]) else "UNKNOWN"
        return "CHANGE_REVIEW"
    if board:
        if sample is None:
            if isinstance(order, str) and re.fullmatch(
                r"skill-review-v1:[0-9a-f]{64}", order
            ):
                return (
                    "SKILL_DUPLICATE_REVIEW"
                    if job.get("provider") == "codex"
                    and job.get("kind") == "analyze"
                    and not job.get("paths")
                    else "UNKNOWN"
                )
            return "ORDER_FALLBACK" if digest(order) else "UNKNOWN"
        from . import rag_advisor

        try:
            expected = rag_advisor.signature(
                job["project"], rag_advisor.validate(sample)
            )
        except (ValueError, KeyError, TypeError):
            return "UNKNOWN"
        return "RAG_ADVISOR" if order == expected else "UNKNOWN"
    if triage is not None:
        return (
            "TRIAGE"
            if isinstance(triage, dict) and digest(triage.get("signature"))
            else "UNKNOWN"
        )
    return "REVIEW" if review else "PRIMARY"


def record(row, job, attempt, observed, complete, wall):
    buckets = row.setdefault("cost_by_source", {})
    name = source(job)
    if name not in buckets:
        buckets[name] = {
            "attempts": 0,
            "reported": 0,
            "complete": 0,
            "tokens": None,
            "failed": 0,
            "failed_tokens": None,
            "failed_reported": 0,
            "timed": 0,
            "seconds": None,
        }
    part = buckets[name]
    part["attempts"] += 1
    failed = attempt.get("failed") is True
    part["failed"] += int(failed)
    if observed is not None:
        part["reported"] += 1
        part["complete"] += int(complete)
        part["tokens"] = (part["tokens"] or 0) + observed
        if failed:
            part["failed_reported"] += 1
            part["failed_tokens"] = (part["failed_tokens"] or 0) + observed
    if wall is not None:
        part["timed"] += 1
        part["seconds"] = (part["seconds"] or 0) + wall


def advisor_cost(job):
    """Expose a job total only for a closed, comparable Codex ledger."""
    from . import lab_metrics

    unknown = {"attempts": None, "complete_attempts": None, "tokens": None}
    if (
        source(job) != "RAG_ADVISOR"
        or not isinstance(job.get("attempts"), list)
        or job["status"] not in {"COMPLETED", "FAILED", "CANCELLED"}
    ):
        return unknown
    attempts = lab_metrics.valid_attempts(job)
    try:
        if not lab_lifecycle.ledger_intact(job, attempts):
            return unknown
    except (TypeError, ValueError):
        return unknown
    observations = [usage.measurement(a) for a in attempts]
    complete = sum(full for _, full in observations)
    result = {"attempts": len(attempts), "complete_attempts": complete, "tokens": None}
    if complete != len(attempts):
        return result
    if any(a["provider"] != "codex" or usage.conflict(a) for a in attempts):
        return result
    if len(attempts) > 1:
        labels = {
            lab_metrics.group(job, a, i == len(attempts) - 1)[1]
            for i, a in enumerate(attempts)
        }
        if "UNKNOWN" in labels or len(labels) != 1:
            return result
    result["tokens"] = sum(tokens for tokens, _ in observations)
    return result
